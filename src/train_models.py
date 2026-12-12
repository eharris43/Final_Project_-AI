"""Train the CSC 411 red-reflectance networks for the selected MERL materials."""

import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.brdf_inputs import encode
from src.export_model import export
from src.network import Network


ROOT = Path(__file__).resolve().parents[1]
MATERIALS = ("white-marble", "chrome", "red-plastic", "green-acrylic", "gold-metallic-paint")
PRIMARY = "white-marble"
EPOCHS = 150
HIDDEN = 32
LEARNING_RATE = 0.01
BATCH_SIZE = 8192
SEED = 411


def load_split(material):
    table = np.loadtxt(ROOT / "data" / f"{material}.txt")
    train = np.loadtxt(ROOT / "results" / "splits" / material / "train_indices.txt", dtype=int)
    test = np.loadtxt(ROOT / "results" / "splits" / material / "test_indices.txt", dtype=int)
    return table, train, test


def prepare(table, rows):
    angles = table[rows, :4]
    X = encode(angles, "angles_scaled")
    y = np.log1p(np.maximum(table[rows, 4:5], 0.0))
    return X, y


def main():
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    summary_rows = []
    for material in MATERIALS:
        print(f"training {material}...", flush=True)
        table, train_rows, test_rows = load_split(material)
        X_train, y_train = prepare(table, train_rows)
        X_test, y_test = prepare(table, test_rows)
        mean, std = X_train.mean(axis=0), X_train.std(axis=0)
        std = np.where(std == 0.0, 1.0, std)
        X_train = (X_train - mean) / std
        X_test = (X_test - mean) / std

        net = Network([4, HIDDEN, 1], hidden_activation="tanh", seed=SEED)
        net.input_encoding = "angles_scaled"
        net.output_transform = "log1p"
        net.input_mean, net.input_std = mean, std
        history = net.fit(
            X_train, y_train, epochs=EPOCHS, learning_rate=LEARNING_RATE,
            batch_size=BATCH_SIZE, validation_data=(X_test, y_test), seed=SEED, patience=10,
        )

        weights_path = results / ("weights.txt" if material == PRIMARY else f"weights-{material}.txt")
        net.save(weights_path)
        export(net, results / "models" / f"{material}.nnw", material)
        with (results / f"{material}_errors.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(("epoch", "train_log_mse", "test_log_mse"))
            writer.writerows((i + 1, tr, va) for i, (tr, va) in enumerate(zip(history["train_loss"], history["validation_loss"])))
        best_epoch = int(np.argmin(history["validation_loss"]) + 1)
        summary_rows.append((material, best_epoch, history["train_loss"][best_epoch - 1], history["validation_loss"][best_epoch - 1]))
        fig, axis = plt.subplots(figsize=(7, 4.5))
        epochs = np.arange(1, len(history["train_loss"]) + 1)
        axis.plot(epochs, history["train_loss"], label="training error", color="red")
        axis.plot(epochs, history["validation_loss"], label="test error", color="blue")
        axis.set(xlabel="training epochs", ylabel="log(1 + reflectance) MSE", title=f"{material} training")
        axis.legend()
        fig.tight_layout()
        fig.savefig(results / f"{material}_errors.png", dpi=160)
        plt.close(fig)
        print(f"  epochs={len(history['train_loss'])} train={history['train_loss'][-1]:.6f} test={history['validation_loss'][-1]:.6f}", flush=True)

    with (results / "training_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("material", "epochs", "train_log_mse", "test_log_mse"))
        writer.writerows(summary_rows)


if __name__ == "__main__":
    main()
