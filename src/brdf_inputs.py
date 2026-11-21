"""Input encodings for the network.  PROVIDED - DO NOT MODIFY.

The renderer (renderer/brdf_render.cpp) feeds your network exactly what this
file computes, so if you train with encode() from here, the renderer and your
training agree by construction.

    from src.brdf_inputs import encode
    X = encode(angles, "isotropic")          # angles: shape (n, 4): theta_in, phi_in, theta_out, phi_out

Set your network's input_encoding attribute to the name you train with, and
input_mean / input_std if you standardize the encoded inputs (X - mean) / std.

Encodings (all angles in radians):

    "angles"         theta_in, phi_in, theta_out, phi_out                         (4 inputs)
    "angles_scaled"  theta_in/(pi/2), phi_in/(2 pi), theta_out/(pi/2), phi_out/(2 pi)  (4)
    "vectors"        the two directions as unit vectors x, y, z, incoming first   (6)
    "isotropic"      theta_in, theta_out, and the angle between the two azimuths,
                     arccos(cos(phi_out - phi_in)), which lies in [0, pi]         (3)
    "halfdiff"       theta_half, theta_diff, phi_diff (Rusinkiewicz), with phi_diff
                     folded into [0, pi) as MERL stores it                        (3)
"""

import numpy as np

SIZES = {"angles": 4, "angles_scaled": 4, "vectors": 6, "isotropic": 3, "halfdiff": 3}


def directions(theta, phi):
    """Unit vectors for arrays of (theta, phi)."""
    s = np.sin(theta)
    return np.stack([s * np.cos(phi), s * np.sin(phi), np.cos(theta)], axis=-1)


def _rotate(v, axis, angle):
    """Rotates each row of v about a fixed unit axis by angle (one per row): Rodrigues' formula."""
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    a = np.broadcast_to(axis, v.shape)
    dot = (a[:, 0] * v[:, 0] + a[:, 1] * v[:, 1] + a[:, 2] * v[:, 2])[:, None] * (1.0 - c)
    cross = np.stack([a[:, 1] * v[:, 2] - a[:, 2] * v[:, 1], a[:, 2] * v[:, 0] - a[:, 0] * v[:, 2],
                      a[:, 0] * v[:, 1] - a[:, 1] * v[:, 0]], axis=1)
    return (v * c + a * dot) + cross * s


def half_diff(theta_in, phi_in, theta_out, phi_out):
    """(theta_half, theta_diff, phi_diff) for arrays of directions, as in MERL's reader."""
    # Same operations, in the same order, as MERL's reader: the half vector from the raw incoming and
    # outgoing vectors, and the rotation applied to a normalized copy of the incoming one.
    wi, wo = directions(theta_in, phi_in), directions(theta_out, phi_out)
    h = (wi + wo) / 2.0
    h = h / np.sqrt(h[:, 0] * h[:, 0] + h[:, 1] * h[:, 1] + h[:, 2] * h[:, 2])[:, None]
    theta_h = np.arccos(np.clip(h[:, 2], -1, 1))
    phi_h = np.arctan2(h[:, 1], h[:, 0])
    wn = wi / np.sqrt(wi[:, 0] * wi[:, 0] + wi[:, 1] * wi[:, 1] + wi[:, 2] * wi[:, 2])[:, None]
    d = _rotate(_rotate(wn, np.array([0.0, 0.0, 1.0]), -phi_h), np.array([0.0, 1.0, 0.0]), -theta_h)
    theta_d = np.arccos(np.clip(d[:, 2], -1, 1))
    phi_d = np.arctan2(d[:, 1], d[:, 0])
    phi_d = np.where(phi_d < 0, phi_d + np.pi, phi_d)
    return theta_h, theta_d, phi_d


def encode(angles, encoding, mean=None, std=None):
    """Network inputs, shape (n, SIZES[encoding]), for angles of shape (n, 4)."""
    a = np.asarray(angles, dtype=float).reshape(-1, 4)
    ti, pi, to, po = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    if encoding == "angles":
        X = a.copy()
    elif encoding == "angles_scaled":
        X = np.stack([ti / (np.pi / 2), pi / (2 * np.pi), to / (np.pi / 2), po / (2 * np.pi)], axis=1)
    elif encoding == "vectors":
        X = np.concatenate([directions(ti, pi), directions(to, po)], axis=1)
    elif encoding == "isotropic":
        X = np.stack([ti, to, np.arccos(np.clip(np.cos(po - pi), -1, 1))], axis=1)
    elif encoding == "halfdiff":
        X = np.stack(half_diff(ti, pi, to, po), axis=1)
    else:
        raise ValueError(f"unknown input_encoding {encoding!r}; expected one of {sorted(SIZES)}")
    if mean is not None:
        X = X - np.asarray(mean, dtype=float)
    if std is not None:
        X = X / np.asarray(std, dtype=float)
    return X


def decode(outputs, transform):
    """Reflectance from network outputs: undoes the output transform ("none" or "log1p")."""
    y = np.asarray(outputs, dtype=float)
    if transform == "none":
        return y
    if transform == "log1p":
        return np.expm1(y)
    raise ValueError(f"unknown output_transform {transform!r}; expected 'none' or 'log1p'")
