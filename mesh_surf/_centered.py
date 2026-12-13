"""Mean Jacobian bounds from first-order Taylor cancellation."""

from typing import NamedTuple

import numpy as np

from ._bounds import _unit_box
from ._cell_bounds import _PAD


def _cross(a, b):
    i, j = [1, 2, 0], [2, 0, 1]
    return a[:, i] * b[:, j] - a[:, j] * b[:, i]


class MeanSamples(NamedTuple):
    sites: np.ndarray
    shift: np.ndarray
    point: np.ndarray
    du: np.ndarray
    dv: np.ndarray


def mean_samples(surface, key, low, high, tri):
    """Evaluate position and both tangents just once per element."""
    shift = 8 * np.spacing(np.maximum(abs(low), abs(high)))
    if tri is None:
        sites = low * 0.5 + high * 0.5
    else:
        # Each corner may itself be an interval after a midpoint cut.
        vertices = tri[:, :, 0] * 0.5 + tri[:, :, 1] * 0.5
        sites = (vertices / 3).sum(axis=1)
        shift += (tri[:, :, 1] - tri[:, :, 0]).max(axis=1)
    sites = np.clip(sites, low, high)
    args = () if key == -1 else (int(key),)
    return MeanSamples(sites, shift, *surface._evaluate(*args, *sites.T, "++", 1, local=True))


def centered(samples, rows, low, high, fields, box, factors, inside, lower, upper):
    """Tighten the mean on a single regular cell, in scaled tangent units."""
    sites, shift = samples.sites[rows], samples.shift[rows]
    valid = inside & (box.min_abs() > 0).any(axis=1) & ((sites > low) & (sites < high)).all(axis=1)
    if not valid.any():
        return lower, upper
    su, sv = factors[:, :1], factors[:, 1:2]
    _, u, v, uu, uv, vv = fields
    unit = _unit_box(box)
    # Treat the two tangent scales as constants throughout this box.
    u, v = u / su, v / sv
    gu = (unit * (_cross(uu / su, v) + _cross(u, uv / sv))).sum()
    gv = (unit * (_cross(uv / su, v) + _cross(u, vv / sv))).sum()
    error = 0.0
    for k, g in enumerate((gu, gv)):
        # The constant part of the gradient integrates to zero about
        # the mean. E|x-mean| is span/4 for rectangles. For a triangle,
        # variance = sum((vertex-mean)^2)/12 <= span^2/18, so the
        # same bound holds by Cauchy-Schwarz.
        width = high[:, k] - low[:, k]
        error += (g.hi - g.lo) * width / 8 + g.max_abs() * shift[:, k]
    indices = rows[valid]
    du, dv = samples.du[indices], samples.dv[indices]
    estimate = np.full(len(low), np.nan)
    estimate[valid] = np.hypot.reduce(np.cross(du / su[valid], dv / sv[valid]), axis=1)
    radius = error * (1 + _PAD) + _PAD * 8
    a, b = np.maximum(lower, estimate - radius), np.minimum(upper, estimate + radius)
    useful = (a <= b) & (error >= 0) & np.isfinite(radius)
    return np.where(useful, a, lower), np.where(useful, b, upper)
