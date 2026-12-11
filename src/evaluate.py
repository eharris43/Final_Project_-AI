"""Evaluate saved CSC 411 models in reflectance, log, and angle-pair error terms."""

import csv
from pathlib import Path

import numpy as np

from src.brdf_inputs import decode, encode
from src.network import Network


ROOT = Path(__file__).resolve().parents[1]
MATERIALS = ("white-marble", "chrome", "red-plastic", "green-acrylic", "gold-metallic-paint")


def main():
    rows = []
    for material in MATERIALS:
        table = np.loadtxt(ROOT / "data" / f"{material}.txt")
        test = np.loadtxt(ROOT / "results" / "splits" / material / "test_indices.txt", dtype=int)
        net = Network.load(ROOT / "results" / ("weights.txt" if material == "white-marble" else f"weights-{material}.txt"))
        X = encode(table[test, :4], net.input_encoding, net.input_mean, net.input_std)
        actual = table[test, 4]
        predicted = decode(net.forward(X).ravel(), net.output_transform)
        raw_error = (predicted - actual) ** 2
        log_error = (np.log1p(np.maximum(predicted, 0.0)) - np.log1p(actual)) ** 2
        pair = table[test][:, (0, 2)]
        pair_path = ROOT / "results" / f"{material}_pair_errors.csv"
        with pair_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(("theta_in", "theta_out", "test_mse"))
            for theta_in, theta_out in sorted(set(map(tuple, pair))):
                mask = (pair[:, 0] == theta_in) & (pair[:, 1] == theta_out)
                writer.writerow((theta_in, theta_out, float(raw_error[mask].mean())))
        best_pair = max(
            ((float(e), float(ti), float(to)) for (ti, to), e in zip(
                sorted(set(map(tuple, pair))),
                [raw_error[(pair[:, 0] == ti) & (pair[:, 1] == to)].mean() for ti, to in sorted(set(map(tuple, pair)))],
            )),
            key=lambda item: item[0],
        )
        curve = np.genfromtxt(ROOT / "results" / f"{material}_errors.csv", delimiter=",", names=True)
        best_epoch = int(curve["epoch"][np.argmin(curve["test_log_mse"])])
        rows.append((material, best_epoch, float(raw_error.mean()), float(log_error.mean()), *best_pair))

    with (ROOT / "results" / "materials.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("material", "best_epoch", "raw_mse", "log_mse", "worst_pair_mse", "worst_theta_in", "worst_theta_out"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
