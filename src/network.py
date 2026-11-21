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
        raise NotImplementedError("initialize self.weights (column 0 of each matrix holds the bias weights)")

    def forward(self, X):
        """Outputs for a batch of inputs.

        X has shape (n_samples, layer_sizes[0]); the result has shape
        (n_samples, layer_sizes[-1]). Each layer computes z = W x, where x is the
        previous layer's outputs with x_0 = 1 put in front (for the bias weights
        in column 0 of W). Hidden layers apply hidden_activation to z; the
        output layer applies nothing (linear).
        """
        raise NotImplementedError

    def save(self, path):
        """Writes layer_sizes, hidden_activation, the four input/output attributes and every weight (bias weights included) to a text file.

        This is your final weights file. Describe its format in your README.
        """
        raise NotImplementedError

    @classmethod
    def load(cls, path):
        """A Network read back from a file written by save()."""
        raise NotImplementedError
