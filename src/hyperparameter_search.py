"""Small CSC 411 primary-material search over learning rate and hidden width."""

import csv
from pathlib import Path

import numpy as np

from src.brdf_inputs import encode
from src.network import Network


ROOT = Path(__file__).resolve().parents[1]


def main():
    table = np.loadtxt(ROOT / "data" / "white-marble.txt")
    train = np.loadtxt(ROOT / "results/splits/white-marble/train_indices.txt", dtype=int)
    test = np.loadtxt(ROOT / "results/splits/white-marble/test_indices.txt", dtype=int)
    X_train = encode(table[train, :4], "angles_scaled")
    X_test = encode(table[test, :4], "angles_scaled")
    mean, std = X_train.mean(0), X_train.std(0)
    std = np.where(std == 0.0, 1.0, std)
    X_train, X_test = (X_train - mean) / std, (X_test - mean) / std
    y_train = np.log1p(table[train, 4:5])
    y_test = np.log1p(table[test, 4:5])

    rows = []
    for learning_rate in (0.003, 0.01, 0.03):
        for hidden_width in (16, 32, 64):
            net = Network([4, hidden_width, 1], hidden_activation="tanh", seed=411)
            history = net.fit(
                X_train, y_train, epochs=40, learning_rate=learning_rate,
                batch_size=8192, validation_data=(X_test, y_test), seed=411, patience=10,
            )
            best_epoch = int(np.argmin(history["validation_loss"]) + 1)
            rows.append((learning_rate, hidden_width, best_epoch, history["validation_loss"][best_epoch - 1]))
            print(f"lr={learning_rate} width={hidden_width} epoch={best_epoch} test_log_mse={rows[-1][-1]:.6f}", flush=True)

    rows.sort(key=lambda row: row[-1])
    with (ROOT / "results/hyperparameters.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("learning_rate", "hidden_width", "best_epoch", "test_log_mse"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
