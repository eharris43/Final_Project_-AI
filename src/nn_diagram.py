"""Draws your trained network as an SVG diagram.  PROVIDED - DO NOT MODIFY.

    python3 -m src.nn_diagram results/weights.txt results/network.svg

loads your network with Network.load() from src/network.py, walks it layer by
layer, and writes an SVG file you can open in any web browser. You can also
call it from your own code after training:

    from src.nn_diagram import write_svg
    write_svg(net, "results/network.svg", input_names=["θi", "φi", "θo", "φo"])

What the diagram shows:
  - one column per layer, one circle per neuron (very wide layers show their
    first and last neurons, with the full count in the label);
  - one line per weight: green for positive, red for negative, wider and darker
    for larger magnitude;
  - each layer's size and activation function above it;
  - the bias weight w_j0 of each neuron and the value of each weight as a
    tooltip when you hover over it in a browser.

The only things it reads from your network are the attributes the assignment
page's directions require (see Network in src/network.py):

    net.layer_sizes        list of ints, input size first, output size last
    net.weights            list of numpy arrays, weights[l].shape == (layer_sizes[l+1], layer_sizes[l] + 1);
                           column 0 holds the bias weights w_j0 (they multiply x_0 = 1)
    net.hidden_activation  "tanh", "relu", "sigmoid" or "leaky_relu"

The output layer is always drawn as linear, because a regression network's
output layer is linear.
"""

import sys
from xml.sax.saxutils import escape

MAX_SHOWN = 16          # a layer wider than this shows its first and last neurons
SHOWN_EACH_END = 7
POSITIVE, NEGATIVE = "#2f855a", "#c53030"
WIDTH, HEIGHT = 960, 600
MARGIN_X, TOP, BOTTOM = 130, 104, 104
LABEL_SIZE, LEGEND_SIZE = 22, 18   # px; large enough to read when the diagram is shown at 720 px wide


def check(net):
    """Raises ValueError, with a message saying what is wrong, if net does not have the required attributes."""
    for name in ("layer_sizes", "weights", "hidden_activation"):
        if not hasattr(net, name):
            raise ValueError(f"the network has no attribute '{name}' (see the directions on the assignment page)")
    sizes = [int(n) for n in net.layer_sizes]
    if len(sizes) < 3:
        raise ValueError(f"layer_sizes {sizes} needs an input, at least one hidden layer, and an output")
    if len(net.weights) != len(sizes) - 1:
        raise ValueError(f"{len(sizes)} layers need {len(sizes) - 1} weight matrices; found {len(net.weights)}")
    for l, w in enumerate(net.weights):
        if tuple(w.shape) != (sizes[l + 1], sizes[l] + 1):
            raise ValueError(f"weights[{l}] has shape {tuple(w.shape)}; expected {(sizes[l + 1], sizes[l] + 1)} "
                             f"(rows = neurons in layer {l + 1}; column 0 = their bias weights, "
                             f"then one column per neuron in layer {l})")
    if net.hidden_activation not in ("tanh", "relu", "sigmoid", "leaky_relu"):
        raise ValueError(f"hidden_activation is {net.hidden_activation!r}; "
                         "expected 'tanh', 'relu', 'sigmoid' or 'leaky_relu'")
    return sizes


def shown(n):
    """Indices of the neurons drawn for a layer of n, with None where the gap goes."""
    if n <= MAX_SHOWN:
        return list(range(n))
    return list(range(SHOWN_EACH_END)) + [None] + list(range(n - SHOWN_EACH_END, n))


def positions(sizes):
    """{(layer, neuron): (x, y)} for every drawn neuron, and the gap position of each wide layer."""
    pos, gaps = {}, {}
    columns = len(sizes)
    for l, n in enumerate(sizes):
        x = MARGIN_X + l * (WIDTH - 2 * MARGIN_X) / (columns - 1)
        slots = shown(n)
        step = (HEIGHT - TOP - BOTTOM) / max(len(slots), 1)
        for k, idx in enumerate(slots):
            y = TOP + step * (k + 0.5)
            if idx is None:
                gaps[l] = (x, y)
            else:
                pos[(l, idx)] = (x, y)
    return pos, gaps


def layer_label(l, sizes, activation):
    """The text above a layer's column."""
    if l == 0:
        return f"Input ({sizes[0]})"
    if l == len(sizes) - 1:
        return f"Output ({sizes[l]}) · linear"
    return f"Hidden {l} ({sizes[l]}) · {activation}"


def render_svg(net, input_names=None, output_names=None):
    """The diagram of net as an SVG string."""
    sizes = check(net)
    pos, gaps = positions(sizes)
    largest = max(float(abs(w).max()) for w in net.weights) or 1.0
    radius = 12 if max(len(shown(n)) for n in sizes) <= 12 else 7
    total = sum(w.size for w in net.weights)
    arch = "-".join(str(n) for n in sizes)

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" width="{WIDTH}" height="{HEIGHT}" '
           f'font-family="Helvetica, Arial, sans-serif" data-layer-sizes="{",".join(map(str, sizes))}" '
           f'data-hidden-activation="{escape(net.hidden_activation)}" role="img">',
           f'<title>Fully connected network {arch}, {net.hidden_activation} hidden activation, {total} parameters</title>',
           f'<rect x="0" y="0" width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>']

    # Edges first, so neurons sit on top of them.
    out.append('<g class="edges">')
    for l, w in enumerate(net.weights):
        for j in shown(sizes[l + 1]):
            for i in shown(sizes[l]):
                if i is None or j is None:
                    continue
                value = float(w[j, i + 1])          # column 0 is the bias weight
                strength = abs(value) / largest
                (x1, y1), (x2, y2) = pos[(l, i)], pos[(l + 1, j)]
                out.append(f'<line class="edge" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                           f'stroke="{POSITIVE if value >= 0 else NEGATIVE}" '
                           f'stroke-width="{0.4 + 2.6 * strength:.2f}" stroke-opacity="{0.15 + 0.75 * strength:.2f}">'
                           f'<title>w[{l}][{j}][{i}] = {value:.4g}</title></line>')
    out.append('</g>')

    out.append('<g class="neurons">')
    for (l, n), (x, y) in sorted(pos.items()):
        if l == 0:
            tip = f"input {n}"
        else:
            tip = f"layer {l}, neuron {n}, bias weight w{n}0 = {float(net.weights[l - 1][n, 0]):.4g}"
        out.append(f'<circle class="neuron" cx="{x:.1f}" cy="{y:.1f}" r="{radius}" fill="#ffffff" '
                   f'stroke="#2d3748" stroke-width="1.5"><title>{escape(tip)}</title></circle>')
    for l, (x, y) in gaps.items():
        hidden = sizes[l] - 2 * SHOWN_EACH_END
        out.append(f'<g class="ellipsis"><title>{hidden} more neurons not drawn</title>'
                   + "".join(f'<circle cx="{x:.1f}" cy="{y + dy:.1f}" r="2" fill="#4a5568"/>' for dy in (-6, 0, 6))
                   + '</g>')
    out.append('</g>')

    out.append(f'<g class="labels" font-size="{LABEL_SIZE}" fill="#2d3748">')
    for l in range(len(sizes)):
        x = MARGIN_X + l * (WIDTH - 2 * MARGIN_X) / (len(sizes) - 1)
        name, _, kind = layer_label(l, sizes, net.hidden_activation).partition(" · ")   # two lines: name, activation
        out.append(f'<text x="{x:.1f}" y="{TOP - 60}" text-anchor="middle" font-weight="bold">{escape(name)}'
                   f'<tspan x="{x:.1f}" dy="{LABEL_SIZE + 4}" font-weight="normal" font-style="italic">{escape(kind)}</tspan></text>')
    for names, layer, anchor, dx in ((input_names, 0, "end", -radius - 8),
                                     (output_names, len(sizes) - 1, "start", radius + 8)):
        if names:
            for n, name in enumerate(names):
                if (layer, n) in pos:
                    x, y = pos[(layer, n)]
                    out.append(f'<text x="{x + dx:.1f}" y="{y + LABEL_SIZE * 0.35:.1f}" text-anchor="{anchor}">'
                               f'{escape(str(name))}</text>')
    out.append('</g>')

    # Two legend rows: the colors and the parameter count, then what line width means.
    y, left, right, dy = HEIGHT - 62, 40, WIDTH - 40, LEGEND_SIZE * 0.35
    out.append(f'<g class="legend" font-size="{LEGEND_SIZE}" fill="#2d3748">'
               f'<line x1="{left}" y1="{y}" x2="{left + 36}" y2="{y}" stroke="{POSITIVE}" stroke-width="4"/>'
               f'<text x="{left + 44}" y="{y + dy:.1f}">positive weight</text>'
               f'<line x1="{left + 210}" y1="{y}" x2="{left + 246}" y2="{y}" stroke="{NEGATIVE}" stroke-width="4"/>'
               f'<text x="{left + 254}" y="{y + dy:.1f}">negative weight</text>'
               f'<text x="{right}" y="{y + dy:.1f}" text-anchor="end" font-weight="bold">{total} parameters</text>'
               f'<text x="{left}" y="{y + 32 + dy:.1f}">line width and darkness: |weight| (largest {largest:.3g})</text></g>')
    out.append('</svg>')
    return "\n".join(out) + "\n"


def write_svg(net, path, input_names=None, output_names=None):
    """Writes the diagram of net to path."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(render_svg(net, input_names, output_names))


def main(argv):
    if len(argv) != 3:
        print("usage: python3 -m src.nn_diagram <weights file> <output .svg>")
        return 2
    from src.network import Network
    net = Network.load(argv[1])
    outputs = ["r"] if net.layer_sizes[-1] == 1 else ["r", "g", "b"][: net.layer_sizes[-1]]
    write_svg(net, argv[2], output_names=outputs)
    print(f"wrote {argv[2]}: {'-'.join(map(str, net.layer_sizes))} network, {net.hidden_activation}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
