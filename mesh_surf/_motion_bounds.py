"""Numerical enclosures for the whole straight path of a fixed-weight edit."""

import numpy as np

from ._bounds import Bounds
from ._cell_bounds import _PAD


def _cross(a, b):
    i, j = [1, 2, 0], [2, 0, 1]
    return a[:, i] * b[:, j] - a[:, j] * b[:, i]


def _scale(a, b):
    scale = a.max_abs().max(axis=1, keepdims=True)
    return tuple(Bounds(x.lo / scale, x.hi / scale) for x in (a, b))


def swept(u, v, du, dv):
    """Lower projected area ratio and upper normal angle over t in [0,1]."""
    u, du = _scale(u, du)
    v, dv = _scale(v, dv)
    n = _cross(u, v)
    linear = _cross(u, dv) + _cross(du, v)
    quad = _cross(du, dv)
    # A parametric quadratic lies inside its three Bernstein ordinates.
    # N(t) - N(0) has controls zero, linear/2 and linear + quad.
    squared = (n**2).sum()
    lower = np.ones(len(n.lo))
    transverse = np.zeros_like(lower)
    for change in (linear * 0.5, linear + quad):
        lower = np.minimum(lower, 1 + ((n * change).sum() / squared).lo)
        cross = _cross(n, change)
        transverse = np.maximum(transverse, np.hypot.reduce(cross.max_abs(), axis=1) / squared.lo)
    lower -= _PAD * (1 + abs(lower))
    valid = (squared.lo > _PAD**2) & np.isfinite(lower) & np.isfinite(transverse)
    angle = np.arctan2(transverse + _PAD, lower) + _PAD
    return np.where(valid, lower, -np.inf), np.where(valid & (lower > 0), angle, np.inf)
