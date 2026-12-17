"""Bounds on a physical affine motion with a residual velocity ball."""

import numpy as np


def affine_path(L, error, pad, *, aspect=False):
    """Return length bounds for x + t (L x + e) with |x|=1 and |e|≤error."""

    def result(low, high, k=np.inf):
        return (low, high, k) if aspect else (low, high)

    if not np.isfinite(error) or not np.isfinite(L).all() or error < 0:
        return result(0.0, np.inf)
    try:
        largest = np.linalg.norm(np.eye(3) + L, ord=2)
        slow = np.linalg.eigvalsh(0.5 * L + 0.5 * L.T)[0]
    except np.linalg.LinAlgError:
        return result(0.0, np.inf)
    if not np.isfinite(largest) or not np.isfinite(slow):
        return result(0.0, np.inf)
    slack = pad * (1 + np.linalg.norm(L) + error)
    # Project along the initial vector. Its projected speed is bounded
    # below by the minimum eigenvalue of the symmetric part of L.
    low = max(0.0, min(1.0, 1 + slow - error - slack))
    high = max(1.0, largest + error + slack)
    try:
        floor, _, ratio = time_bounds(L, error, pad, aspect=True)
    except np.linalg.LinAlgError:
        return result(low, high)
    if np.isfinite(floor).all():
        low = max(low, min(1.0, float(floor.min())))
    return result(low, high, ratio)


def _metric_controls(L, spans):
    """Three Bernstein ordinates of (I+tL)ᵀ(I+tL) in each time span."""
    times = np.linspace(0.0, 1.0, spans + 1)
    frames = np.eye(3) + times[:, None, None] * L
    grams = frames.swapaxes(1, 2) @ frames
    cross = frames[:-1].swapaxes(1, 2) @ frames[1:]
    mixed = 0.5 * cross + 0.5 * cross.swapaxes(1, 2)
    return times, grams, mixed


def _spectrum(L, spans, *, spread=False):
    times, grams, mixed = _metric_controls(L, spans)
    values = np.linalg.eigvalsh(np.concatenate((grams, mixed)))
    start, end = values[:spans], values[1 : spans + 1]
    lo = np.minimum(start[:, 0], end[:, 0])
    # Eigenvalue concavity bounds the metric from below. Convexity
    # of the norm bounds expansion using only the endpoint matrices.
    mixed_lower = values[spans + 1 :, 0]
    # The linear interpolant differs from the true metric by at
    # most h² ||L||² / 4. This can beat a negative middle ordinate.
    sag = np.sum(L * L) * (0.25 / spans**2)
    lo = np.maximum(np.minimum(lo, mixed_lower), lo - sag)
    hi = np.maximum(start[:, 2], end[:, 2])
    if spread:
        # Spectral diameter is convex on symmetric matrices.
        width = values[:, 2] - values[:, 0]
        gap = np.maximum(np.maximum(width[:spans], width[1 : spans + 1]), width[spans + 1 :])
        return times, lo, hi, gap
    return times, lo, hi


def time_bounds(L, error, pad, spans=16, *, aspect=False):
    """Enclose stretches under an unknown error in the fitted derivative."""
    t, lo, hi, width = _spectrum(L, spans, spread=True)
    slack = pad * (1 + np.sum(L * L))
    low = np.maximum(0.0, np.sqrt(np.maximum(0.0, lo - slack)) - t[1:] * error)
    high = np.sqrt(np.maximum(0.0, hi + slack)) + t[1:] * error
    if aspect:
        with np.errstate(all="ignore"):
            # k² = 1 + spread / sigma_min². Perturb both singular
            # values by at most the residual at the end of this span.
            k = np.sqrt(1 + (width + 2 * slack) / (lo - slack))
            ratio = k + (k + 1) * t[1:] * error / low
            ratio = np.where(low > 0, np.fmin(high / low, ratio), np.inf)
        return low, high, float(np.max(ratio))
    return low, high
