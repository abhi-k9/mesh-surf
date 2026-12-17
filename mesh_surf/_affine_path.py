"""Bounds on a physical affine motion with a residual velocity ball."""

import numpy as np


def affine_path(L, error, pad):
    """Return length bounds for x + t (L x + e) with |x|=1 and |e|≤error."""
    if not np.isfinite(error) or not np.isfinite(L).all():
        return 0.0, np.inf
    try:
        largest = np.linalg.norm(np.eye(3) + L, ord=2)
        slow = np.linalg.eigvalsh(0.5 * L + 0.5 * L.T)[0]
    except np.linalg.LinAlgError:
        return 0.0, np.inf
    if not np.isfinite(largest) or not np.isfinite(slow):
        return 0.0, np.inf
    slack = pad * (1 + np.linalg.norm(L) + error)
    # Project along the initial vector. Its projected speed is bounded
    # below by the minimum eigenvalue of the symmetric part of L.
    low = max(0.0, min(1.0, 1 + slow - error - slack))
    high = max(1.0, largest + error + slack)
    return low, high


def _metric_controls(L, spans):
    """Three Bernstein ordinates of (I+tL)ᵀ(I+tL) in each time span."""
    times = np.linspace(0.0, 1.0, spans + 1)
    frames = np.eye(3) + times[:, None, None] * L
    grams = frames.swapaxes(1, 2) @ frames
    cross = frames[:-1].swapaxes(1, 2) @ frames[1:]
    mixed = 0.5 * cross + 0.5 * cross.swapaxes(1, 2)
    return times, grams, mixed
