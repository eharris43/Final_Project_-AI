"""Extension F: compare how difficult the selected MERL materials are to fit."""

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    metrics = {row["material"]: row for row in read_csv(ROOT / "results/materials.csv")}
    renders = {row["material"]: row for row in read_csv(ROOT / "results/render.csv")}
    rows = []
    for material, metric in metrics.items():
        rows.append({
            "material": material,
            "raw_mse": metric["raw_mse"],
            "log_mse": metric["log_mse"],
            "worst_pair_mse": metric["worst_pair_mse"],
            "image_rmse": renders[material]["image_rmse"],
        })
    rows.sort(key=lambda row: float(row["raw_mse"]), reverse=True)
    with (ROOT / "tracks/material_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("materials ranked by raw test MSE:")
    for row in rows:
        print(f"{row['material']}: raw={float(row['raw_mse']):.6f}, log={float(row['log_mse']):.6f}, image={float(row['image_rmse']):.4f}")


if __name__ == "__main__":
    main()
