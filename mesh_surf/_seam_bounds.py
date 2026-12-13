"""Numerical bounds on trace separation and deviation from a shared chord."""

from typing import NamedTuple

import numpy as np

from ._bounds import Bounds
from ._cell_bounds import _PAD, native_cells, overlaps
from ._paired import chord_errors, samples
from ._spatial import common_frame

_SUBDIVISIONS = 32
_INTERIOR = np.flatnonzero(np.arange(_SUBDIVISIONS) % (_SUBDIVISIONS // 4))
_EXTRA = (_INTERIOR / _SUBDIVISIONS)[None, :, None]


class _Trace(NamedTuple):
    width: np.ndarray
    bend: Bounds
    scale: np.ndarray
    shift: np.ndarray


def _directional(cells, path):
    """Bound dS/dt and d²S/dt² for each native chord parameterized on [0,1]."""
    n = len(path)
    low, high = path.min(axis=1), path.max(axis=1)
    delta = path[:, 1] - path[:, 0]
    tangent = Bounds(np.full((n, 3), np.inf), np.full((n, 3), -np.inf))
    bend = Bounds(np.full((n, 3), np.inf), np.full((n, 3), -np.inf))
    scale = np.zeros(n)
    shift = np.zeros(n)
    # The interior probes interpolate two native addresses in binary64.
    # Allow for both products and the sum, including translated knot axes.
    rounding = 4 * np.spacing(np.maximum(abs(low), abs(high)))
    rounding[low == high] = 0
    for rows, size, inside, fields in overlaps(cells, low, high):
        _, du, dv, uu, uv, vv = fields
        x, y = delta[rows].T[:, :, None]
        first = du * x + dv * y
        np.minimum.at(tangent.lo, rows, first.lo)
        np.maximum.at(tangent.hi, rows, first.hi)
        if inside.any():
            second = (uu * x + uv * y) * x + (uv * x + vv * y) * y
            np.minimum.at(bend.lo, rows[inside], second.lo[inside])
            np.maximum.at(bend.hi, rows[inside], second.hi[inside])
        # Use component magnitudes before cancellation for the allowance.
        speeds = np.column_stack([np.hypot.reduce(d.max_abs(), axis=1) for d in (du, dv)])
        np.maximum.at(scale, rows, size + (abs(delta[rows]) * speeds).sum(axis=1))
        np.maximum.at(shift, rows, (rounding[rows] * speeds).sum(axis=1))
    # A segment crossing a knot has no enclosing smooth cell.
    missing = bend.lo > bend.hi
    bend.lo[missing], bend.hi[missing] = -np.inf, np.inf
    width = tangent.hi - tangent.lo
    scale[~(width >= 0).all(axis=1)] = np.inf
    return _Trace(width, bend, scale, shift)


def _maximum(gaps, width, curvature):
    """Maximize (1-t)g0 + t g1 + C t(1-t) over each probe interval."""
    h = 1 / (gaps.shape[-1] - 1)
    c = np.hypot.reduce(np.fmin(h * width, (0.5 * h * h) * curvature), axis=-1)[..., None]
    left, right = gaps[..., :-1], gaps[..., 1:]
    excess = np.maximum(0, c - abs(right - left))
    # The vertex is interior only when C exceeds the endpoint difference.
    fraction = np.divide(excess, c, out=np.zeros_like(excess), where=c > 0)
    return (np.maximum(left, right) + (excess * 0.25) * fraction).max(axis=-1)


def _enclose(cells, paths, probes, limits, refine):
    """Column zero measures A-B. Column one measures max(|A-L|, |B-L|)."""
    a, b = (_directional(group, path) for group, path in zip(cells, paths, strict=True))
    # Subtracting a straight chord changes neither derivative widths nor
    # second derivatives. A common envelope covers both incident traces.
    width = np.stack((a.width + b.width, np.maximum(a.width, b.width)), axis=1)
    curvature = np.stack(
        ((a.bend - b.bend).max_abs(), np.maximum(a.bend.max_abs(), b.bend.max_abs())), axis=1
    )
    measured = probes.max(axis=-1)
    shift = (a.shift + b.shift)[:, None]
    direct = _maximum(probes[..., ::4], width, curvature)
    quarters = _maximum(probes, width, curvature) + shift
    estimate = np.fmin(direct, quarters)
    # One set of extra evaluations tightens both tests. A known failure
    # on either one already requires shared subdivision.
    rows = np.flatnonzero((measured <= limits).all(axis=1) & (estimate > limits).any(axis=1))
    if len(rows):
        fine = refine(rows)
        measured[rows] = fine.max(axis=-1)
        tighter = _maximum(fine, width[rows], curvature[rows]) + shift[rows]
        estimate[rows] = np.fmin(estimate[rows], tighter)
    estimate = np.maximum(measured, estimate)
    pad = _PAD * ((a.scale + b.scale)[:, None] + estimate)
    result = np.nextafter(estimate + pad, np.inf)
    result[~np.isfinite(result)] = np.inf
    return result, measured


class SeamBounds:
    """Cache the native nets per side and chart for one synchronization."""

    def __init__(self, surfaces):
        self.surfaces = surfaces
        self.frame = common_frame(*surfaces)
        self.cache = ({}, {})

    def _cells(self, side, chart):
        cache = self.cache[side]
        if chart not in cache:
            selected = None if chart == -1 else [chart]
            cache.update(native_cells(self.surfaces[side], selected, self.frame))
        return cache[chart]

    def enclose(self, charts, paths, gap, error, endpoints, limits):
        """Bound gap and chord residual on the same rounded world segments."""
        cells = [self._cells(i, chart) for i, chart in enumerate(charts)]
        floor = _PAD * sum(min(s.scales.min() for _, _, s in group) for group in cells)
        probes = np.stack((gap, error), axis=1)
        result = np.empty((len(gap), 2))
        measured = np.empty_like(result)

        def refine(rows):
            values = []
            for surface, chart, uv in zip(self.surfaces, charts, paths, strict=True):
                key = None if chart == -1 else int(chart)
                values.append(
                    samples(surface, key, uv[rows, 0], uv[rows, 1], frame=self.frame, t=_EXTRA)
                )
            fine = np.empty((len(rows), 2, _SUBDIVISIONS + 1))
            fine[:, :, :: _SUBDIVISIONS // 4] = probes[rows]
            fine[:, 0, _INTERIOR] = np.hypot.reduce(values[0] - values[1], axis=2)
            fine[:, 1, _INTERIOR] = chord_errors(
                *values, endpoints[rows, 0], endpoints[rows, 1], t=_EXTRA
            )
            return fine

        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            for start in range(0, len(gap), 1024):
                block = slice(start, start + 1024)
                result[block], measured[block] = _enclose(
                    cells,
                    [uv[block] for uv in paths],
                    probes[block],
                    limits,
                    lambda rows, start=start: refine(start + rows),
                )
        return result, measured, floor
