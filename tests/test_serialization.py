"""Regression test for the saved-network contract used by the renderer."""

import numpy as np

from src.network import Network


def test_training_and_save_load_preserve_predictions_and_metadata(tmp_path):
    rng = np.random.default_rng(2026)
    X = rng.normal(size=(32, 4))
    y = (X[:, :1] - 0.5 * X[:, 1:2])
    net = Network([4, 6, 1], hidden_activation="tanh", seed=411)
    net.input_encoding = "angles_scaled"
    net.output_transform = "log1p"
    net.input_mean = X.mean(axis=0)
    net.input_std = np.where(X.std(axis=0) == 0, 1.0, X.std(axis=0))
    net.fit(X, y, epochs=3, learning_rate=0.01, batch_size=8, seed=411)

    path = tmp_path / "weights.txt"
    net.save(path)
    loaded = Network.load(path)

    assert loaded.input_encoding == net.input_encoding
    assert loaded.output_transform == net.output_transform
    np.testing.assert_allclose(loaded.input_mean, net.input_mean)
    np.testing.assert_allclose(loaded.input_std, net.input_std)
    np.testing.assert_allclose(loaded.forward(X), net.forward(X), rtol=1e-10, atol=1e-12)
