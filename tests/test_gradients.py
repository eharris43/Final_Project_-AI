"""Student checks for the hand-written backpropagation and split behavior."""

import numpy as np

from src.network import Network
from src.splits import stratified_indices


def test_backpropagation_matches_finite_difference():
    rng = np.random.default_rng(411)
    net = Network([3, 4, 1], hidden_activation="tanh", seed=7)
    X, y = rng.normal(size=(5, 3)), rng.normal(size=(5, 1))
    _, analytical = net.loss_and_gradients(X, y)
    epsilon, maximum_error = 1e-6, 0.0
    for layer, weights in enumerate(net.weights):
        for index in np.ndindex(weights.shape):
            original = weights[index]
            weights[index] = original + epsilon
            plus = np.mean((net.forward(X) - y) ** 2)
            weights[index] = original - epsilon
            minus = np.mean((net.forward(X) - y) ** 2)
            weights[index] = original
            numerical = (plus - minus) / (2.0 * epsilon)
            maximum_error = max(maximum_error, abs(numerical - analytical[layer][index]))
    assert maximum_error < 1e-5


def test_training_reduces_error():
    rng = np.random.default_rng(12)
    X = rng.normal(size=(64, 3))
    y = 0.5 * X[:, :1] - 0.25 * X[:, 1:2]
    net = Network([3, 8, 1], seed=411)
    before = np.mean((net.forward(X) - y) ** 2)
    net.fit(X, y, epochs=20, learning_rate=0.03, batch_size=16, seed=411)
    assert np.mean((net.forward(X) - y) ** 2) < before


def test_split_contains_every_polar_angle_pair_in_both_sets():
    angles = np.array([[ti, 0.0, to, 0.0] for ti in range(4) for to in range(4) for _ in range(10)])
    train, test = stratified_indices(angles, seed=411)
    assert set(map(tuple, angles[train][:, (0, 2)])) == set(map(tuple, angles[test][:, (0, 2)]))
