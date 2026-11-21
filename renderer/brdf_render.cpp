// brdf_render.cpp - renders your trained networks beside the measured MERL materials.
// PROVIDED - DO NOT MODIFY.
//
// Build (once):
//     g++ -O2 -std=c++17 -pthread -o renderer/brdf_render renderer/brdf_render.cpp
//
// Render every network you exported with src/export_model.py:
//     ./renderer/brdf_render results/models/*.nnw
//
// For each model, the renderer finds the measured material brdf/<material>.binary and draws one
// row of three spheres, lit by one directional light and seen from straight ahead:
//
//     measured (from the MERL file)  |  your network  |  difference, x4 (darker = more wrong)
//
// It writes results/render.png (one row per material, in the order listed on screen) and
// results/render.csv (the image error for each material), and prints the same table.
// A 411 network predicts red only, so its row is drawn in gray from the red channel.
//
// Options:
//     -o FILE           output image (default results/render.png)
//     --size N          pixels per sphere (default 256)
//     --light-theta D   light angle from the viewing direction, degrees (default 35)
//     --light-phi D     light direction around the viewing direction, degrees (default 45)
//     --exposure X      brightness multiplier (default 1)
//     --brdf-dir DIR    where the MERL files are (default brdf)
//
// Check mode, used by the provided tests:
//     ./renderer/brdf_render --eval results/models/<material>.nnw < angles.txt
// reads lines "theta_in phi_in theta_out phi_out" (radians) and prints the network's reflectance
// for each, one line per input, after decoding the output transform.
//
// MERL's lookup below follows MERL's reader (BRDFRead.cpp). The dataset is by W. Matusik,
// H. Pfister, M. Brand and L. McMillan, "A Data-Driven Reflectance Model", ACM TOG 22(3), 2003.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

const double PI = 3.14159265358979323846;

// ---------------------------------------------------------------- the network

struct Network {
    std::string material, activation, encoding, transform;
    std::vector<int> sizes;
    std::vector<std::vector<double>> W, b;      // W[l] row-major, sizes[l+1] x sizes[l]
    std::vector<double> mean, std_;

    static Network load(const std::string& path) {
        std::ifstream in(path);
        if (!in) throw std::runtime_error("cannot open " + path);
        Network net;
        std::string line, key;
        auto next = [&](const std::string& want) -> std::istringstream {
            if (!std::getline(in, line)) throw std::runtime_error(path + ": ends before '" + want + "'");
            std::istringstream ss(line);
            ss >> key;
            if (key != want) throw std::runtime_error(path + ": expected '" + want + "', found '" + key + "'");
            return ss;
        };
        auto numbers = [&](std::istringstream& ss) {
            std::vector<double> v; std::string tok;
            while (ss >> tok) { if (tok == "none") return std::vector<double>{}; v.push_back(std::stod(tok)); }
            return v;
        };
        { auto ss = next("nnw"); int version; ss >> version; if (version != 1) throw std::runtime_error(path + ": unknown format version"); }
        { auto ss = next("material"); ss >> net.material; }
        { auto ss = next("layer_sizes"); int n; while (ss >> n) net.sizes.push_back(n); }
        { auto ss = next("hidden_activation"); ss >> net.activation; }
        { auto ss = next("input_encoding"); ss >> net.encoding; }
        { auto ss = next("output_transform"); ss >> net.transform; }
        { auto ss = next("input_mean"); net.mean = numbers(ss); }
        { auto ss = next("input_std"); net.std_ = numbers(ss); }
        for (size_t l = 0; l + 1 < net.sizes.size(); ++l) {
            int rows, cols, idx;
            { auto ss = next("W"); ss >> idx >> rows >> cols; }
            if (rows != net.sizes[l + 1] || cols != net.sizes[l]) throw std::runtime_error(path + ": W shape does not match layer_sizes");
            std::vector<double> w;
            for (int r = 0; r < rows; ++r) {
                if (!std::getline(in, line)) throw std::runtime_error(path + ": W ends early");
                std::istringstream ss(line); double x; int c = 0;
                while (ss >> x) { w.push_back(x); ++c; }
                if (c != cols) throw std::runtime_error(path + ": a W row has the wrong length");
            }
            net.W.push_back(w);
            { auto ss = next("b"); ss >> idx >> rows; }
            if (!std::getline(in, line)) throw std::runtime_error(path + ": b ends early");
            std::istringstream ss(line); std::vector<double> bias; double x;
            while (ss >> x) bias.push_back(x);
            if ((int)bias.size() != net.sizes[l + 1]) throw std::runtime_error(path + ": b has the wrong length");
            net.b.push_back(bias);
        }
        const std::vector<std::string> acts = {"tanh", "relu", "sigmoid", "leaky_relu"};
        if (std::find(acts.begin(), acts.end(), net.activation) == acts.end()) throw std::runtime_error(path + ": unknown hidden_activation " + net.activation);
        if (net.transform != "none" && net.transform != "log1p") throw std::runtime_error(path + ": unknown output_transform " + net.transform);
        if (net.sizes.back() != 1 && net.sizes.back() != 3) throw std::runtime_error(path + ": the output layer must have 1 or 3 neurons");
        return net;
    }

    double act(double z) const {
        if (activation == "tanh") return std::tanh(z);
        if (activation == "relu") return z > 0 ? z : 0;
        if (activation == "sigmoid") return 1.0 / (1.0 + std::exp(-z));
        return z > 0 ? z : 0.01 * z;                           // leaky_relu
    }

    // Reflectance (red, green, blue) for one pair of directions. A 1-output network fills all three with red.
    void eval(const std::vector<double>& x0, double out[3]) const {
        std::vector<double> a = x0, z;
        for (size_t i = 0; i < a.size(); ++i) {
            if (!mean.empty()) a[i] -= mean[i];
            if (!std_.empty()) a[i] /= std_[i];
        }
        const size_t L = W.size();
        for (size_t l = 0; l < L; ++l) {
            const int nin = sizes[l], nout = sizes[l + 1];
            z.assign(nout, 0.0);
            for (int j = 0; j < nout; ++j) {
                double s = b[l][j];
                const double* row = &W[l][(size_t)j * nin];
                for (int i = 0; i < nin; ++i) s += row[i] * a[i];
                z[j] = (l + 1 == L) ? s : act(s);              // linear output layer
            }
            a.swap(z);
        }
        for (int c = 0; c < 3; ++c) {
            double y = a[sizes.back() == 1 ? 0 : c];
            out[c] = transform == "log1p" ? std::expm1(y) : y;
        }
    }
};

// ---------------------------------------------------------------- geometry and encodings

void dir(double theta, double phi, double v[3]) {
    v[0] = std::sin(theta) * std::cos(phi); v[1] = std::sin(theta) * std::sin(phi); v[2] = std::cos(theta);
}

// Rotates v about a unit axis by angle (Rodrigues), as MERL's reader does.
void rotate(const double v[3], const double axis[3], double angle, double out[3]) {
    const double c = std::cos(angle), s = std::sin(angle);
    const double d = (axis[0] * v[0] + axis[1] * v[1] + axis[2] * v[2]) * (1.0 - c);
    const double cr[3] = {axis[1] * v[2] - axis[2] * v[1], axis[2] * v[0] - axis[0] * v[2], axis[0] * v[1] - axis[1] * v[0]};
    for (int k = 0; k < 3; ++k) out[k] = (v[k] * c + axis[k] * d) + cr[k] * s;
}

void half_diff(double ti, double pi, double to, double po, double& th, double& phh, double& td, double& pd) {
    // Same operations, in the same order, as MERL's reader (std_coords_to_half_diff_coords): the half
    // vector from the raw vectors, the rotation applied to a normalized copy of the incoming one.
    double wi[3], wo[3], h[3], wn[3];
    dir(ti, pi, wi); dir(to, po, wo);
    for (int k = 0; k < 3; ++k) h[k] = (wi[k] + wo[k]) / 2.0;
    const double n = std::sqrt(h[0] * h[0] + h[1] * h[1] + h[2] * h[2]);
    for (int k = 0; k < 3; ++k) h[k] /= n;
    const double ni = std::sqrt(wi[0] * wi[0] + wi[1] * wi[1] + wi[2] * wi[2]);
    for (int k = 0; k < 3; ++k) wn[k] = wi[k] / ni;
    th = std::acos(std::max(-1.0, std::min(1.0, h[2])));
    phh = std::atan2(h[1], h[0]);
    const double normal[3] = {0, 0, 1}, binormal[3] = {0, 1, 0};
    double tmp[3], d[3];
    rotate(wn, normal, -phh, tmp);
    rotate(tmp, binormal, -th, d);
    td = std::acos(std::max(-1.0, std::min(1.0, d[2])));
    pd = std::atan2(d[1], d[0]);
}

// Must match src/brdf_inputs.py exactly.
std::vector<double> encode(const std::string& e, double ti, double pi, double to, double po) {
    if (e == "angles") return {ti, pi, to, po};
    if (e == "angles_scaled") return {ti / (PI / 2), pi / (2 * PI), to / (PI / 2), po / (2 * PI)};
    if (e == "vectors") { double a[3], b[3]; dir(ti, pi, a); dir(to, po, b); return {a[0], a[1], a[2], b[0], b[1], b[2]}; }
    if (e == "isotropic") return {ti, to, std::acos(std::max(-1.0, std::min(1.0, std::cos(po - pi))))};
    if (e == "halfdiff") {
        double th, ph, td, pd; half_diff(ti, pi, to, po, th, ph, td, pd);
        if (pd < 0) pd += PI;
        return {th, td, pd};
    }
    throw std::runtime_error("unknown input_encoding " + e);
}

// ---------------------------------------------------------------- the measured material (MERL)

struct Merl {
    std::vector<double> data;                    // red block, green block, blue block
    static constexpr int TH = 90, TD = 90, PD = 180;

    static Merl load(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("cannot open " + path);
        int32_t dims[3];
        in.read(reinterpret_cast<char*>(dims), sizeof dims);
        const long n = (long)dims[0] * dims[1] * dims[2];
        if (!in || n != (long)TH * TD * PD) throw std::runtime_error(path + ": not a MERL BRDF file (dimensions)");
        Merl m; m.data.resize(3 * (size_t)n);
        in.read(reinterpret_cast<char*>(m.data.data()), (std::streamsize)(m.data.size() * sizeof(double)));
        if (!in) throw std::runtime_error(path + ": file is shorter than its dimensions say");
        return m;
    }

    static int clampi(int v, int hi) { return v < 0 ? 0 : (v > hi ? hi : v); }

    void lookup(double ti, double pi, double to, double po, double out[3]) const {
        double th, ph, td, pd;
        half_diff(ti, pi, to, po, th, ph, td, pd);
        const int ith = th <= 0 ? 0 : clampi((int)std::sqrt(th / (PI / 2) * TH * TH), TH - 1);
        const int itd = clampi((int)(td / (PI / 2) * TD), TD - 1);
        if (pd < 0) pd += PI;
        const int ipd = clampi((int)(pd / PI * PD), PD - 1);
        const size_t ind = (size_t)ipd + (size_t)itd * PD + (size_t)ith * PD * TD, n = (size_t)TH * TD * PD;
        out[0] = data[ind] * (1.0 / 1500.0);
        out[1] = data[ind + n] * (1.15 / 1500.0);
        out[2] = data[ind + 2 * n] * (1.66 / 1500.0);
    }
};

// ---------------------------------------------------------------- PNG output (uncompressed, standard library only)

uint32_t crc32(const unsigned char* p, size_t n, uint32_t c = 0xffffffffu) {
    static uint32_t table[256]; static bool ready = false;
    if (!ready) { for (uint32_t i = 0; i < 256; ++i) { uint32_t r = i; for (int k = 0; k < 8; ++k) r = r & 1 ? 0xedb88320u ^ (r >> 1) : r >> 1; table[i] = r; } ready = true; }
    for (size_t i = 0; i < n; ++i) c = table[(c ^ p[i]) & 0xff] ^ (c >> 8);
    return c;
}

void write_png(const std::string& path, int w, int h, const std::vector<unsigned char>& rgb) {
    std::vector<unsigned char> raw;                       // each row: filter byte 0, then RGB
    for (int y = 0; y < h; ++y) { raw.push_back(0); raw.insert(raw.end(), rgb.begin() + (size_t)y * w * 3, rgb.begin() + (size_t)(y + 1) * w * 3); }
    std::vector<unsigned char> z = {0x78, 0x01};          // zlib stream of stored deflate blocks
    uint32_t a = 1, bsum = 0;
    for (unsigned char c : raw) { a = (a + c) % 65521; bsum = (bsum + a) % 65521; }
    for (size_t off = 0; off < raw.size() || off == 0; off += 65535) {
        const size_t len = std::min<size_t>(65535, raw.size() - off);
        z.push_back(off + len >= raw.size() ? 1 : 0);
        z.push_back(len & 0xff); z.push_back(len >> 8); z.push_back(~len & 0xff); z.push_back((~len >> 8) & 0xff);
        z.insert(z.end(), raw.begin() + off, raw.begin() + off + len);
        if (off + len >= raw.size()) break;
    }
    const uint32_t adler = (bsum << 16) | a;
    for (int s = 24; s >= 0; s -= 8) z.push_back((adler >> s) & 0xff);
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path);
    auto be32 = [&](uint32_t v) { unsigned char q[4] = {(unsigned char)(v >> 24), (unsigned char)(v >> 16), (unsigned char)(v >> 8), (unsigned char)v}; out.write((char*)q, 4); };
    auto chunk = [&](const char* type, const std::vector<unsigned char>& body) {
        be32((uint32_t)body.size());
        std::vector<unsigned char> tb(type, type + 4); tb.insert(tb.end(), body.begin(), body.end());
        out.write((char*)tb.data(), (std::streamsize)tb.size());
        be32(crc32(tb.data(), tb.size()) ^ 0xffffffffu);
    };
    const unsigned char sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    out.write((const char*)sig, 8);
    std::vector<unsigned char> ihdr = {(unsigned char)(w >> 24), (unsigned char)(w >> 16), (unsigned char)(w >> 8), (unsigned char)w,
                                       (unsigned char)(h >> 24), (unsigned char)(h >> 16), (unsigned char)(h >> 8), (unsigned char)h, 8, 2, 0, 0, 0};
    chunk("IHDR", ihdr); chunk("IDAT", z); chunk("IEND", {});
}

// ---------------------------------------------------------------- rendering

struct Options { std::string out = "results/render.png", brdf_dir = "brdf"; int size = 256; double light_theta = 35, light_phi = 45, exposure = 1; };

double tone(double c) { c = std::max(c, 0.0); return 255.0 * std::pow(c / (1 + c), 1 / 2.2); }

// Renders one row (measured | network | difference) into img at row index r; returns the image RMSE in [0, 1].
double render_row(const Network& net, const Merl* merl, const Options& o, int r, int W, std::vector<unsigned char>& img) {
    const int S = o.size;
    const double lt = o.light_theta * PI / 180, lp = o.light_phi * PI / 180;
    const double light[3] = {std::sin(lt) * std::cos(lp), std::sin(lt) * std::sin(lp), std::cos(lt)}, view[3] = {0, 0, 1};
    const bool gray = net.sizes.back() == 1;
    std::vector<double> sq(S, 0.0); std::vector<long> cnt(S, 0);
    auto work = [&](int y0, int y1) {
        for (int py = y0; py < y1; ++py) for (int px = 0; px < S; ++px) {
            const double sx = (px + 0.5) / S * 2 - 1, sy = 1 - (py + 0.5) / S * 2, rr = sx * sx + sy * sy;
            unsigned char* cells[3];
            for (int k = 0; k < 3; ++k) cells[k] = &img[(((size_t)r * S + py) * W + (size_t)k * S + px) * 3];
            if (rr > 1) { for (auto c : cells) c[0] = c[1] = c[2] = 255; continue; }
            const double n[3] = {sx, sy, std::sqrt(1 - rr)};
            double t[3] = {n[2], 0, -n[0]}; double tl = std::sqrt(t[0] * t[0] + t[2] * t[2]);
            if (tl < 1e-9) { t[0] = 1; t[2] = 0; tl = 1; }
            for (double& q : t) q /= tl;
            const double bn[3] = {n[1] * t[2] - n[2] * t[1], n[2] * t[0] - n[0] * t[2], n[0] * t[1] - n[1] * t[0]};
            auto local = [&](const double w[3], double out[3]) {
                out[0] = w[0] * t[0] + w[1] * t[1] + w[2] * t[2];
                out[1] = w[0] * bn[0] + w[1] * bn[1] + w[2] * bn[2];
                out[2] = w[0] * n[0] + w[1] * n[1] + w[2] * n[2];
            };
            double li[3], lo[3]; local(light, li); local(view, lo);
            double m[3] = {0, 0, 0}, p[3] = {0, 0, 0};
            if (li[2] > 0) {
                const double ti = std::min(std::acos(li[2]), PI / 2 - 1e-6), pi = std::fmod(std::atan2(li[1], li[0]) + 2 * PI, 2 * PI);
                const double to = std::min(std::acos(lo[2]), PI / 2 - 1e-6), po = std::fmod(std::atan2(lo[1], lo[0]) + 2 * PI, 2 * PI);
                if (merl) merl->lookup(ti, pi, to, po, m);
                net.eval(encode(net.encoding, ti, pi, to, po), p);
                const double s = li[2] * o.exposure * 2;
                for (int c = 0; c < 3; ++c) { m[c] = std::max(m[c], 0.0) * s; p[c] = std::max(p[c], 0.0) * s; }
                if (gray) { m[1] = m[2] = m[0]; p[1] = p[2] = p[0]; }
            }
            double diff = 0;
            for (int c = 0; c < 3; ++c) {
                const double a = tone(m[c]), q = tone(p[c]);
                cells[0][c] = merl ? (unsigned char)a : 230; cells[1][c] = (unsigned char)q;
                diff += std::fabs(a - q); sq[py] += (a - q) * (a - q) / (255.0 * 255.0); cnt[py]++;
            }
            const unsigned char d = merl ? (unsigned char)std::max(0.0, 255 - 4 * diff / 3) : 230;
            cells[2][0] = cells[2][1] = cells[2][2] = d;
        }
    };
    const int nt = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> pool;
    for (int k = 0; k < nt; ++k) pool.emplace_back(work, S * k / nt, S * (k + 1) / nt);
    for (auto& th : pool) th.join();
    double total = 0; long n = 0;
    for (int y = 0; y < S; ++y) { total += sq[y]; n += cnt[y]; }
    return n ? std::sqrt(total / n) : 0;
}

int usage() {
    std::cerr << "usage: brdf_render [options] results/models/<material>.nnw [more .nnw files]\n"
                 "       brdf_render --eval results/models/<material>.nnw < angles.txt\n"
                 "options: -o FILE  --size N  --light-theta DEG  --light-phi DEG  --exposure X  --brdf-dir DIR\n";
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Options o; std::vector<std::string> models;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto val = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error(a + " needs a value"); return argv[++i]; };
            if (a == "--eval") {
                const Network net = Network::load(val());
                double ti, pi, to, po, out[3];
                std::cout.precision(17);
                while (std::cin >> ti >> pi >> to >> po) {
                    net.eval(encode(net.encoding, ti, pi, to, po), out);
                    if (net.sizes.back() == 1) std::cout << out[0] << "\n";
                    else std::cout << out[0] << " " << out[1] << " " << out[2] << "\n";
                }
                return 0;
            }
            else if (a == "-o") o.out = val();
            else if (a == "--size") o.size = std::stoi(val());
            else if (a == "--light-theta") o.light_theta = std::stod(val());
            else if (a == "--light-phi") o.light_phi = std::stod(val());
            else if (a == "--exposure") o.exposure = std::stod(val());
            else if (a == "--brdf-dir") o.brdf_dir = val();
            else if (a == "-h" || a == "--help") return usage();
            else if (!a.empty() && a[0] == '-') throw std::runtime_error("unknown option " + a);
            else models.push_back(a);
        }
        if (models.empty()) return usage();
        if (o.size < 16 || o.size > 2048) throw std::runtime_error("--size must be between 16 and 2048");
        const int S = o.size, W = 3 * S, H = S * (int)models.size();
        std::vector<unsigned char> img((size_t)W * H * 3, 255);
        std::string csv = "row,material,network,image_rmse,measured\n";
        std::printf("%-4s %-28s %-18s %-14s %s\n", "row", "material", "network", "image RMSE", "measured data");
        for (size_t r = 0; r < models.size(); ++r) {
            const Network net = Network::load(models[r]);
            const std::string merl_path = o.brdf_dir + "/" + net.material + ".binary";
            Merl merl; bool have = true;
            try { merl = Merl::load(merl_path); } catch (const std::exception&) { have = false; }
            const double e = render_row(net, have ? &merl : nullptr, o, (int)r, W, img);
            std::string arch; for (size_t k = 0; k < net.sizes.size(); ++k) arch += (k ? "-" : "") + std::to_string(net.sizes[k]);
            char rmse[32]; std::snprintf(rmse, sizeof rmse, "%.4f", e);
            std::printf("%-4zu %-28s %-18s %-14s %s\n", r + 1, net.material.c_str(), arch.c_str(), have ? rmse : "-", have ? merl_path.c_str() : ("not found: " + merl_path).c_str());
            csv += std::to_string(r + 1) + "," + net.material + "," + arch + "," + (have ? std::string(rmse) : "") + "," + (have ? merl_path : "") + "\n";
        }
        write_png(o.out, W, H, img);
        const std::string csv_path = o.out.substr(0, o.out.find_last_of('.')) + ".csv";
        std::ofstream(csv_path) << csv;
        std::printf("\nwrote %s (%d x %d): columns are measured | network | difference x4\nwrote %s\n", o.out.c_str(), W, H, csv_path.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "brdf_render: " << e.what() << "\n";
        return 1;
    }
}
