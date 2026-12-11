"""Repeatable, direction-stratified train/validation/test splits for MERL tables."""

from pathlib import Path

import numpy as np


def stratified_indices(angles, fractions=(0.5, 0.5), seed=411):
    """Return disjoint row-index arrays, stratified by (theta_in, theta_out).

    The first four columns of ``angles`` are theta_in, phi_in, theta_out, phi_out.
    Each theta-in/theta-out group is shuffled independently, so every split gets
    rows from every pair of polar angles.
    """
    angles = np.asarray(angles)
    if angles.ndim != 2 or angles.shape[1] < 4:
        raise ValueError("angles must have at least four columns")
    fractions = np.asarray(fractions, dtype=float)
    if len(fractions) < 2 or np.any(fractions <= 0) or not np.isclose(fractions.sum(), 1.0):
        raise ValueError("fractions must be at least two positive values summing to 1")

    rng = np.random.default_rng(seed)
    groups = {}
    for row, (theta_in, theta_out) in enumerate(angles[:, (0, 2)]):
        groups.setdefault((theta_in, theta_out), []).append(row)
    result = [[] for _ in fractions]
    for rows in groups.values():
        rows = np.asarray(rows, dtype=int)
        rng.shuffle(rows)
        exact = fractions * len(rows)
        counts = np.floor(exact).astype(int)
        for i in np.argsort(-(exact - counts))[:len(rows) - counts.sum()]:
            counts[i] += 1
        start = 0
        for bucket, count in zip(result, counts):
            bucket.extend(rows[start:start + count].tolist())
            start += count
    return tuple(np.asarray(bucket, dtype=int) for bucket in result)


def split_table(table, fractions=(0.5, 0.5), seed=411, save_dir=None):
    """Split a table and optionally save each set's reproducible row indices."""
    table = np.asarray(table)
    indices = stratified_indices(table[:, :4], fractions=fractions, seed=seed)
    if save_dir is not None:
        directory = Path(save_dir)
        directory.mkdir(parents=True, exist_ok=True)
        names = ("train", "validation", "test")
        for name, rows in zip(names, indices):
            np.savetxt(directory / f"{name}_indices.txt", rows, fmt="%d")
    return tuple(table[rows] for rows in indices), indices
