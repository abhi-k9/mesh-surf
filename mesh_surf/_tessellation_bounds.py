"""Numerical interpolation bounds over a complete UV triangle.

Subtracting an affine function preserves interpolation error. Center the
derivative intervals for a bound that also holds across C0 knots. On a
single smooth cell use the smaller of this and the Taylor remainder.
"""

import numpy as np

from ._cell_bounds import _PAD, native_cells, overlaps


def check_bounded(bounded):
    if not isinstance(bounded, (bool, np.bool_)):
        raise TypeError("bounded must be a boolean")


def local_points(surface, chart, uv):
    """Evaluate before world rounding, including for the cell probe cache."""
    args = () if chart == -1 else (int(chart),)
    x, y = np.moveaxis(uv, -1, 0)
    return surface._evaluate(*args, x, y, "++", 0, local=True)[0]


def _lattice(n):
    """Barycentric sites newly introduced when doubling the resolution."""
    i, j = np.tril_indices(n + 1)
    keep = (i % 2 != 0) | (j % 2 != 0)
    return np.column_stack((n - i, i - j, j))[keep] / n


_LEVELS = {n: _lattice(n) for n in (4, 8, 16, 32, 64)}


def _tighten(surface, chart, uv, xyz, estimate, peak, first, second, shift, targets):
    """Test similar subtriangles without changing the linear interpolant."""
    low, high = uv.min(axis=1), uv.max(axis=1)
    # No finer level can beat the known peak plus its own UV allowance
    # and the smallest available remainder.
    limit = max(_LEVELS)
    floor = 6 * shift + np.hypot.reduce(np.fmin(first / limit, second / (limit * limit)), axis=1)
    for n, weights in _LEVELS.items():
        active = np.flatnonzero((estimate > targets) & (peak + floor <= targets))
        if not len(active):
            break
        # Limit temporary evaluation arrays, even at the finest resolution.
        chunk = max(1, 8192 // len(weights))
        for start in range(0, len(active), chunk):
            rows = active[start : start + chunk]
            sites = np.clip(weights @ uv[rows], low[rows, None], high[rows, None])
            delta = local_points(surface, chart, sites) - weights @ xyz[rows]
            residual = np.hypot.reduce(delta, axis=2).max(axis=1)
            peak[rows] = np.maximum(peak[rows], residual)
            remainder = np.fmin(first[rows] / n, second[rows] / (n * n))
            # Dyadic weights are exact. Allow for three products and
            # their sum in each interpolated native coordinate.
            finer = peak[rows] + 6 * shift[rows] + np.hypot.reduce(remainder, axis=1)
            estimate[rows] = np.maximum(peak[rows], np.fmin(estimate[rows], finer))


def _enclose(cells, surface, chart, uv, xyz, error, targets):
    """Enclose the spline minus the stored affine interpolant on each triangle."""
    n = len(uv)
    low, high = uv.min(axis=1), uv.max(axis=1)
    exact = local_points(surface, chart, uv)
    corners = np.hypot.reduce(exact - xyz, axis=-1).max(axis=1)
    midpoints = error[:, :3].max(axis=1)
    upper = np.full((n, 2, 3), -np.inf)
    lower = np.full_like(upper, np.inf)
    second = np.full((n, 3), np.inf)
    spans = high - low
    scale = np.zeros(n)
    for rows, size, inside, fields in overlaps(cells, low, high):
        _, du, dv, uu, mixed, vv = fields
        for axis, field in enumerate((du, dv)):
            np.minimum.at(lower[:, axis], rows, field.lo)
            np.maximum.at(upper[:, axis], rows, field.hi)
        np.maximum.at(scale, rows, size)
        # Taylor's linear part cancels. Each barycentric variance is at
        # most span²/4 and the absolute mixed moment obeys Cauchy-Schwarz.
        if inside.any():
            x, y = spans[rows[inside]].T[:, :, None]
            remainder = (
                x * (x * uu.max_abs()[inside])
                + 2 * x * (y * mixed.max_abs()[inside])
                + y * (y * vv.max_abs()[inside])
            ) / 8
            np.minimum.at(second, rows[inside], remainder)

    # This enclosure only uses continuity of position between cells. Bound
    # the average absolute deviation along each axis by half its span.
    width = upper - lower
    first = np.einsum("ij,ijk->ik", spans, width) / 4
    magnitude = np.hypot.reduce(np.maximum(abs(upper), abs(lower)), axis=2)
    pad = _PAD * (scale + (spans * magnitude).sum(axis=1))
    direct = corners + np.hypot.reduce(np.fmin(first, second), axis=1)

    # The four triangles between the edge midpoints have half the spans.
    # Use their known corner residuals for a second enclosure at no extra
    # spline evaluations. Allow for rounding in the UV midpoint itself.
    spacing = np.abs(np.spacing(np.maximum(abs(low), abs(high))))
    shift = (spacing * magnitude).sum(axis=1)
    virtual = np.maximum(corners, midpoints + shift)
    virtual += np.hypot.reduce(np.fmin(first / 2, second / 4), axis=1)
    estimate = np.fmin(direct, virtual)
    if targets is not None:
        peak = np.maximum(corners, error.max(axis=1))
        _tighten(surface, chart, uv, xyz, estimate, peak, first, second, shift, targets - pad)
    # A missing interval or an inconsistent hull must never yield a pass.
    estimate[(~(width >= 0)).any(axis=(1, 2))] = np.inf
    return np.nextafter(estimate + pad + _PAD * estimate, np.inf)


class TessellationBounds:
    """Cache the native derivative nets once for a tessellation call."""

    def __init__(self, surface, charts):
        selected = None if charts[0] == -1 else np.unique(charts)
        self.surface = surface
        self.cells = native_cells(surface, selected, surface._origin)
        # At least one triangle remains in every selected chart. The scale
        # allowance for any such triangle is at least its chart minimum.
        self.floor = _PAD * max(
            min(source.scales.min() for _, _, source in group) for group in self.cells.values()
        )

    def enclose(self, chart, uv, xyz, error, targets):
        """Tighten selected triangles against their stored interpolants."""
        cells = self.cells[chart]
        bound = np.empty(len(uv))
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            for start in range(0, len(uv), 1024):
                rows = slice(start, start + 1024)
                bound[rows] = _enclose(
                    cells,
                    self.surface,
                    chart,
                    uv[rows],
                    xyz[rows],
                    error[rows],
                    None if targets is None else targets[rows],
                )
        bound[~np.isfinite(bound)] = np.inf
        return bound

    def exhausted(self, vertex_error, tolerance):
        """Every future estimate retains this corner and its outward allowance."""
        return (
            self.floor > tolerance
            or np.nextafter(vertex_error + _PAD * vertex_error, np.inf) > tolerance
        )
