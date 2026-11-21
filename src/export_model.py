"""Exports a trained network for the renderer.  PROVIDED - DO NOT MODIFY.

    python3 -m src.export_model results/weights-blue-acrylic.txt blue-acrylic

loads your network with Network.load() and writes results/models/<material>.nnw,
the format renderer/brdf_render.cpp reads. <material> is the name of the MERL
file without .binary (brdf/blue-acrylic.binary -> blue-acrylic), so the
renderer can find the measured data to compare against.

Besides the attributes the diagram tool reads, it uses three that tell the
renderer how your network sees its inputs and outputs (see src/brdf_inputs.py):

    net.input_encoding     one of brdf_inputs.SIZES, default "angles"
    net.output_transform   "none" or "log1p", default "none"
    net.input_mean, net.input_std   arrays the encoded inputs are standardized with, or None

Your save() and load() must keep all three.
"""

import os
import sys

import numpy as np

from src.brdf_inputs import SIZES

FORMAT_VERSION = 1


def conventions(net):
    """(input_encoding, output_transform, mean, std), checked against the network's shape."""
    encoding = getattr(net, "input_encoding", "angles")
    transform = getattr(net, "output_transform", "none")
    mean, std = getattr(net, "input_mean", None), getattr(net, "input_std", None)
    if encoding not in SIZES:
        raise ValueError(f"input_encoding is {encoding!r}; expected one of {sorted(SIZES)}")
    if transform not in ("none", "log1p"):
        raise ValueError(f"output_transform is {transform!r}; expected 'none' or 'log1p'")
    n = int(net.layer_sizes[0])
    if SIZES[encoding] != n:
        raise ValueError(f"input_encoding {encoding!r} gives {SIZES[encoding]} inputs but layer_sizes[0] is {n}")
    for name, v in (("input_mean", mean), ("input_std", std)):
        if v is not None and np.asarray(v).shape != (n,):
            raise ValueError(f"{name} must have shape ({n},), not {np.asarray(v).shape}")
    if int(net.layer_sizes[-1]) not in (1, 3):
        raise ValueError(f"the output layer must have 1 (red) or 3 (red, green, blue) neurons")
    return encoding, transform, mean, std


def export(net, path, material):
    """Writes net to path in the renderer's format."""
    encoding, transform, mean, std = conventions(net)
    nums = lambda v: " ".join(format(float(x), ".17g") for x in np.ravel(v))
    lines = [f"nnw {FORMAT_VERSION}", f"material {material}",
             "layer_sizes " + " ".join(str(int(n)) for n in net.layer_sizes),
             f"hidden_activation {net.hidden_activation}", f"input_encoding {encoding}",
             f"output_transform {transform}",
             "input_mean " + (nums(mean) if mean is not None else "none"),
             "input_std " + (nums(std) if std is not None else "none")]
    for l, Wb in enumerate(net.weights):
        Wb = np.asarray(Wb, dtype=float)
        W, b = Wb[:, 1:], Wb[:, 0]          # the renderer's format keeps the bias weights (column 0) apart
        lines.append(f"W {l} {W.shape[0]} {W.shape[1]}")
        lines.extend(nums(row) for row in W)
        lines.append(f"b {l} {b.shape[0]}")
        lines.append(nums(b))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main(argv):
    if len(argv) != 3:
        print("usage: python3 -m src.export_model <weights file> <material>")
        return 2
    from src.network import Network
    net = Network.load(argv[1])
    material = argv[2].removesuffix(".binary").split("/")[-1]
    path = os.path.join("results", "models", f"{material}.nnw")
    export(net, path, material)
    print(f"wrote {path}: {'-'.join(map(str, net.layer_sizes))}, {getattr(net, 'input_encoding', 'angles')}, "
          f"output {getattr(net, 'output_transform', 'none')}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
