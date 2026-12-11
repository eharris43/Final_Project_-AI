"""Your fully connected network for regression.  EDIT THIS FILE.

Write the network from scratch with numpy. No neural network framework
(TensorFlow, PyTorch, Keras, JAX, scikit-learn) may be imported anywhere in
your project.

The provided tests (tests/test_provided.py) and the diagram tool
(src/nn_diagram.py) use the class below through the attributes and methods
listed here. Keep these names and shapes. Add anything else you need:
training, backpropagation, early stopping and so on can live in this file or
in other files under src/.

Attributes
----------
layer_sizes : list of int
    Input size first, output size last. 411: [n_inputs, hidden, 1].
    511: [n_inputs, hidden1, hidden2, 3].
weights : list of numpy arrays, one per layer after the input
    weights[l] has shape (layer_sizes[l+1], layer_sizes[l] + 1). Row j holds
    every weight into neuron j of layer l+1. Column 0 is that neuron's bias
    weight w_j0, which multiplies the constant input x_0 = 1; columns 1 to
    layer_sizes[l] are the weights w_jk from neuron k of layer l. There is no
    separate bias vector.
hidden_activation : str
    "tanh", "relu", "sigmoid" or "leaky_relu" (slope 0.01 for negative inputs).
    Every hidden layer uses it. The output layer is linear.

How the network sees the data (the renderer reproduces these exactly; see src/brdf_inputs.py):

input_encoding : str
    One of src.brdf_inputs.SIZES: "angles", "angles_scaled", "vectors", "isotropic",
    "halfdiff". Default "angles". layer_sizes[0] must equal its number of inputs.
output_transform : str
    "none" if the network predicts reflectance, "log1p" if it predicts log(1 + reflectance).
input_mean, input_std : numpy arrays of shape (layer_sizes[0],), or None
    If you standardize the encoded inputs as (X - input_mean) / input_std, keep the arrays here.

save() and load() must keep all of these.
"""

import json
from pathlib import Path

import numpy as np


class Network:

    def __init__(self, layer_sizes, hidden_activation="tanh", seed=0):
        """A network with the given layer sizes and randomly initialized weights.

        The same seed must give the same initial weights.
        """
        self.layer_sizes = list(layer_sizes)
        self.hidden_activation = hidden_activation
        self.input_encoding = "angles"
        self.output_transform = "none"
        self.input_mean = None
        self.input_std = None
        self.weights = []
        if len(self.layer_sizes) < 3 or any(n <= 0 for n in self.layer_sizes):
            raise ValueError("layer_sizes needs positive input, hidden and output sizes")
        if hidden_activation not in ("tanh", "relu", "sigmoid", "leaky_relu"):
            raise ValueError("unknown hidden activation")

        rng = np.random.default_rng(seed)
        for n_in, n_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            # Xavier initialization works well for tanh and remains a sensible
            # scale for the other supported activations.  Column zero is bias.
            scale = np.sqrt(2.0 / (n_in + n_out))
            self.weights.append(rng.normal(0.0, scale, size=(n_out, n_in + 1)))

    def _activation(self, z):
        if self.hidden_activation == "tanh":
            return np.tanh(z)
        if self.hidden_activation == "relu":
            return np.maximum(z, 0.0)
        if self.hidden_activation == "sigmoid":
            z = np.clip(z, -60.0, 60.0)
            return 1.0 / (1.0 + np.exp(-z))
        return np.where(z > 0.0, z, 0.01 * z)

    def _activation_derivative(self, z):
        if self.hidden_activation == "tanh":
            t = np.tanh(z)
            return 1.0 - t * t
        if self.hidden_activation == "relu":
            return (z > 0.0).astype(float)
        if self.hidden_activation == "sigmoid":
            s = self._activation(z)
            return s * (1.0 - s)
        return np.where(z > 0.0, 1.0, 0.01)

    def forward(self, X):
        """Outputs for a batch of inputs.

        X has shape (n_samples, layer_sizes[0]); the result has shape
        (n_samples, layer_sizes[-1]). Each layer computes z = W x, where x is the
        previous layer's outputs with x_0 = 1 put in front (for the bias weights
        in column 0 of W). Hidden layers apply hidden_activation to z; the
        output layer applies nothing (linear).
        """
        x = np.asarray(X, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.layer_sizes[0]:
            raise ValueError(f"X must have shape (n, {self.layer_sizes[0]})")
        for layer, weights in enumerate(self.weights):
            x = np.hstack([np.ones((len(x), 1)), x]) @ weights.T
            if layer < len(self.weights) - 1:
                x = self._activation(x)
        return x

    def _forward_with_cache(self, X):
        activations = [np.asarray(X, dtype=float)]
        preactivations = []
        x = activations[0]
        for layer, weights in enumerate(self.weights):
            z = np.hstack([np.ones((len(x), 1)), x]) @ weights.T
            preactivations.append(z)
            x = z if layer == len(self.weights) - 1 else self._activation(z)
            activations.append(x)
        return activations, preactivations

    def train_batch(self, X, y, learning_rate=1e-3):
        """Take one mean-squared-error SGD step and return the batch loss."""
        loss, gradients = self.loss_and_gradients(X, y)
        for layer in range(len(self.weights)):
            self.weights[layer] -= learning_rate * gradients[layer]
        return loss

    def loss_and_gradients(self, X, y):
        """Return mean-squared error and its analytical gradient for a batch."""
        target = np.asarray(y, dtype=float).reshape(-1, self.layer_sizes[-1])
        if len(target) != len(X):
            raise ValueError("X and y must have the same number of rows")
        activations, preactivations = self._forward_with_cache(X)
        error = activations[-1] - target
        loss = float(np.mean(error * error))
        delta = 2.0 * error / len(target)
        gradients = [None] * len(self.weights)
        for layer in range(len(self.weights) - 1, -1, -1):
            previous = np.hstack([np.ones((len(target), 1)), activations[layer]])
            gradients[layer] = delta.T @ previous
            if layer:
                delta = (delta @ self.weights[layer][:, 1:]) * self._activation_derivative(preactivations[layer - 1])
        return loss, gradients

    def fit(self, X, y, epochs=150, learning_rate=1e-3, batch_size=256,
            validation_data=None, seed=411, patience=None):
        """Train with shuffled mini-batch SGD and return loss history."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1, self.layer_sizes[-1])
        if len(X) != len(y):
            raise ValueError("X and y must have the same number of rows")
        rng = np.random.default_rng(seed)
        history = {"train_loss": [], "validation_loss": []}
        best = np.inf
        best_weights = None
        stale = 0
        for _ in range(epochs):
            order = rng.permutation(len(X))
            for start in range(0, len(X), batch_size):
                batch = order[start:start + batch_size]
                self.train_batch(X[batch], y[batch], learning_rate)
            train_loss = float(np.mean((self.forward(X) - y) ** 2))
            history["train_loss"].append(train_loss)
            if validation_data is not None:
                vx, vy = validation_data
                val_loss = float(np.mean((self.forward(vx) - vy) ** 2))
                history["validation_loss"].append(val_loss)
                if val_loss < best - 1e-12:
                    best = val_loss
                    best_weights = [w.copy() for w in self.weights]
                    stale = 0
                else:
                    stale += 1
                if patience is not None and stale >= patience:
                    break
        if best_weights is not None:
            self.weights = best_weights
        return history

    def save(self, path):
        """Writes layer_sizes, hidden_activation, the four input/output attributes and every weight (bias weights included) to a text file.

        This is your final weights file. Describe its format in your README.
        """
        payload = {
            "layer_sizes": self.layer_sizes,
            "hidden_activation": self.hidden_activation,
            "input_encoding": self.input_encoding,
            "output_transform": self.output_transform,
            "input_mean": None if self.input_mean is None else np.asarray(self.input_mean).tolist(),
            "input_std": None if self.input_std is None else np.asarray(self.input_std).tolist(),
            "weights": [np.asarray(w, dtype=float).tolist() for w in self.weights],
        }
        Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        """A Network read back from a file written by save()."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        net = cls(payload["layer_sizes"], hidden_activation=payload["hidden_activation"], seed=0)
        net.input_encoding = payload.get("input_encoding", "angles")
        net.output_transform = payload.get("output_transform", "none")
        net.input_mean = None if payload.get("input_mean") is None else np.asarray(payload["input_mean"], dtype=float)
        net.input_std = None if payload.get("input_std") is None else np.asarray(payload["input_std"], dtype=float)
        net.weights = [np.asarray(w, dtype=float) for w in payload["weights"]]
        return net
