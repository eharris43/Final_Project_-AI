"""Provided tests.  DO NOT MODIFY.  They must all pass against your network.

Run them from the top folder of your repository:

    python3 -m pytest tests/test_provided.py -v

They check that src/network.py keeps the interface the assignment page's
directions require, that your forward pass is the one those attributes
describe (hidden activation on every hidden layer, linear output), that
save() and load() round-trip, that the diagram tool can traverse your
network, and that your finished project has its weights file and diagram.

Set your course in course.txt (411 or 511) before running them. Write your own
tests (gradient check, error falling, reshuffling) in other files under tests/.
"""

import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

import shutil
import subprocess

from src.brdf_inputs import SIZES, decode, encode
from src.export_model import export
from src.network import Network
from src.nn_diagram import render_svg

ROOT = Path(__file__).resolve().parent.parent
SVG = "{http://www.w3.org/2000/svg}"
FRAMEWORK = re.compile(r"^\s*(?:import|from)\s+(torch|tensorflow|keras|jax|sklearn|flax|theano|mxnet)\b", re.M)

ACTIVATIONS = {
    "tanh": np.tanh,
    "relu": lambda z: np.maximum(z, 0.0),
    "sigmoid": lambda z: 1.0 / (1.0 + np.exp(-z)),
    "leaky_relu": lambda z: np.where(z > 0, z, 0.01 * z),
}


def course():
    text = (ROOT / "course.txt").read_text().strip()
    assert text in ("411", "511"), f"course.txt must contain 411 or 511, not {text!r}"
    return text


def small_sizes():
    """A small network of the required shape for this course."""
    return [4, 5, 1] if course() == "411" else [4, 5, 6, 3]


@pytest.fixture
def net():
    return Network(small_sizes(), hidden_activation="tanh", seed=7)


def by_hand(net, X):
    """The forward pass the attributes describe, computed independently of your code."""
    x = X
    last = len(net.weights) - 1
    for l, W in enumerate(net.weights):
        z = np.hstack([np.ones((len(x), 1)), x]) @ W.T     # x_0 = 1 for the bias weights in column 0
        x = z if l == last else ACTIVATIONS[net.hidden_activation](z)
    return x


def test_weights_have_the_required_shapes(net):
    sizes = small_sizes()
    assert net.layer_sizes == sizes
    assert len(net.weights) == len(sizes) - 1
    for l in range(len(sizes) - 1):
        assert net.weights[l].shape == (sizes[l + 1], sizes[l] + 1), \
            f"weights[{l}]: one row per neuron of layer {l + 1}; column 0 for the bias weights, then one per neuron of layer {l}"


def test_initial_weights_are_random_but_seeded():
    a = Network(small_sizes(), seed=1)
    b = Network(small_sizes(), seed=1)
    c = Network(small_sizes(), seed=2)
    assert all(np.array_equal(x, y) for x, y in zip(a.weights, b.weights)), "same seed, different weights"
    assert not all(np.array_equal(x, y) for x, y in zip(a.weights, c.weights)), "different seeds, same weights"
    assert all(np.std(w) > 0 for w in a.weights), "a weight matrix is constant"


def test_forward_returns_one_row_per_sample(net):
    X = np.random.default_rng(0).uniform(-1, 1, (9, 4))
    assert net.forward(X).shape == (9, small_sizes()[-1])


@pytest.mark.parametrize("activation", sorted(ACTIVATIONS))
def test_forward_applies_the_hidden_activation_and_a_linear_output(activation):
    net = Network(small_sizes(), hidden_activation=activation, seed=3)
    X = np.random.default_rng(1).uniform(-2, 2, (11, 4))
    np.testing.assert_allclose(net.forward(X), by_hand(net, X), rtol=1e-6, atol=1e-9)


def test_save_and_load_give_the_same_network(net, tmp_path):
    path = tmp_path / "weights.txt"
    net.input_encoding, net.output_transform = "angles_scaled", "log1p"
    net.input_mean, net.input_std = np.array([0.1, 0.2, 0.3, 0.4]), np.array([1.5, 2.0, 0.5, 1.0])
    net.save(path)
    assert path.read_text(encoding="utf-8").strip(), "save() wrote an empty file"
    back = Network.load(path)
    assert back.layer_sizes == net.layer_sizes and back.hidden_activation == net.hidden_activation
    assert back.input_encoding == "angles_scaled" and back.output_transform == "log1p", \
        "save()/load() must keep input_encoding and output_transform"
    np.testing.assert_allclose(back.input_mean, net.input_mean, err_msg="save()/load() must keep input_mean")
    np.testing.assert_allclose(back.input_std, net.input_std, err_msg="save()/load() must keep input_std")
    X = np.random.default_rng(2).uniform(-1, 1, (6, 4))
    np.testing.assert_allclose(back.forward(X), net.forward(X), rtol=1e-7, atol=1e-10)


def test_the_diagram_tool_can_traverse_your_network(net):
    root = ET.fromstring(render_svg(net))
    sizes = small_sizes()
    assert root.get("data-layer-sizes") == ",".join(map(str, sizes))
    assert len(root.findall(f".//{SVG}circle[@class='neuron']")) == sum(sizes)
    assert len(root.findall(f".//{SVG}line[@class='edge']")) == sum(a * b for a, b in zip(sizes, sizes[1:]))


def test_no_neural_network_framework_is_imported():
    found = []
    for path in list((ROOT / "src").rglob("*.py")) + list((ROOT / "tracks").rglob("*.py")):
        for name in FRAMEWORK.findall(path.read_text(encoding="utf-8", errors="replace")):
            found.append(f"{path.relative_to(ROOT)} imports {name}")
    assert not found, "; ".join(found)


def test_your_final_weights_file_loads_with_the_required_shape():
    path = ROOT / "results" / "weights.txt"
    assert path.exists(), "results/weights.txt is missing: save your trained network with net.save()"
    trained = Network.load(path)
    if course() == "411":
        assert len(trained.layer_sizes) == 3 and trained.layer_sizes[-1] == 1, \
            f"411 needs one hidden layer and one output; found {trained.layer_sizes}"
    else:
        assert len(trained.layer_sizes) == 4 and trained.layer_sizes[-1] == 3, \
            f"511 needs two hidden layers and three outputs; found {trained.layer_sizes}"


def test_your_network_diagram_matches_your_final_weights():
    path = ROOT / "results" / "network.svg"
    assert path.exists(), ("results/network.svg is missing: run "
                           "python3 -m src.nn_diagram results/weights.txt results/network.svg")
    trained = Network.load(ROOT / "results" / "weights.txt")
    root = ET.parse(path).getroot()
    assert root.get("data-layer-sizes") == ",".join(map(str, trained.layer_sizes)), \
        "results/network.svg was drawn from a different network: run the diagram tool again"


@pytest.fixture(scope="module")
def renderer(tmp_path_factory):
    """The provided renderer, compiled once for these tests."""
    compiler = shutil.which("g++") or shutil.which("clang++")
    assert compiler, "no C++ compiler found: install g++ (see the README)"
    exe = tmp_path_factory.mktemp("renderer") / "brdf_render"
    subprocess.run([compiler, "-O2", "-std=c++17", "-pthread", "-o", str(exe), str(ROOT / "renderer" / "brdf_render.cpp")],
                   check=True, capture_output=True)
    return exe


@pytest.mark.parametrize("encoding", sorted(SIZES))
def test_the_renderer_computes_what_your_network_computes(encoding, renderer, tmp_path):
    out = small_sizes()[-1]
    sizes = [SIZES[encoding]] + small_sizes()[1:]
    net = Network(sizes, hidden_activation="tanh", seed=11)
    net.input_encoding, net.output_transform = encoding, "log1p"
    rng = np.random.default_rng(3)
    net.input_mean, net.input_std = rng.normal(size=sizes[0]), rng.uniform(0.5, 2.0, sizes[0])
    model = tmp_path / "m.nnw"
    export(net, model, "test")
    angles = np.column_stack([rng.uniform(0, 1.5, 20), rng.uniform(0, 6.28, 20), rng.uniform(0, 1.5, 20), rng.uniform(0, 6.28, 20)])
    yours = decode(net.forward(encode(angles, encoding, net.input_mean, net.input_std)), "log1p").reshape(20, out)
    r = subprocess.run([str(renderer), "--eval", str(model)], capture_output=True, text=True, check=True,
                       input="\n".join(" ".join(format(float(x), ".17g") for x in a) for a in angles))
    theirs = np.array([[float(v) for v in line.split()] for line in r.stdout.strip().splitlines()])
    np.testing.assert_allclose(theirs, yours, rtol=1e-9, atol=1e-12)


def test_your_exported_models_load_in_the_renderer(renderer):
    models = sorted((ROOT / "results" / "models").glob("*.nnw"))
    assert models, "results/models/ has no models: export each trained network with python3 -m src.export_model"
    for path in models:
        r = subprocess.run([str(renderer), "--eval", str(path)], input="0.3 0.0 0.3 3.14\n", capture_output=True, text=True)
        assert r.returncode == 0, f"{path.name}: {r.stderr.strip()}"
