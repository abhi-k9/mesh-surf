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


def _enclose(cells, low, high, corners, midpoints):
    """Enclose the spline minus the stored affine interpolant on each triangle."""
    n = len(low)
    upper = np.full((n, 2, 3), -np.inf)
    lower = np.full_like(upper, np.inf)
    second = np.full((n, 3), np.inf)
    spans = high - low
    scale = np.zeros(n)
    for rows, size, inside, fields in overlaps(cells, low, high):
        _, du, dv, uu, uv, vv = fields
        for axis, field in enumerate((du, dv)):
            lower[rows, axis] = np.minimum(lower[rows, axis], field.lo)
            upper[rows, axis] = np.maximum(upper[rows, axis], field.hi)
        scale[rows] = np.maximum(scale[rows], size)
        # Taylor's linear part cancels. Each barycentric variance is at
        # most span²/4 and the absolute mixed moment obeys Cauchy-Schwarz.
        if inside.any():
            x, y = spans[rows[inside]].T[:, :, None]
            second[rows[inside]] = (
                x * (x * uu.max_abs()[inside])
                + 2 * x * (y * uv.max_abs()[inside])
                + y * (y * vv.max_abs()[inside])
            ) / 8

    # This enclosure only uses continuity of position between cells. Bound
    # the average absolute deviation along each axis by half its span.
    width = upper - lower
    first = np.einsum("ij,ijk->ik", spans, width) / 4
    magnitude = np.maximum(abs(upper), abs(lower)).max(axis=2)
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
    # A missing interval or an inconsistent hull must never yield a pass.
    estimate[(~(width >= 0)).any(axis=(1, 2))] = np.inf
    return np.nextafter(estimate + pad + _PAD * estimate, np.inf)


class TessellationBounds:
    """Cache the native derivative nets once for a tessellation call."""

    def __init__(self, surface, charts):
        selected = None if charts[0] == -1 else np.unique(charts)
        self.cells = native_cells(surface, selected, surface._origin)
        # At least one triangle remains in every selected chart. The scale
        # allowance for any such triangle is at least its chart minimum.
        self.floor = _PAD * max(
            min(source.scale.max() for _, _, source in group) for group in self.cells.values()
        )

    def enclose(self, chart, uv, corners, midpoints):
        """Add the maximum error at the three stored vertices and round out."""
        cells = self.cells[chart]
        low, high = uv.min(axis=1), uv.max(axis=1)
        bound = np.empty(len(uv))
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            for start in range(0, len(uv), 1024):
                rows = slice(start, start + 1024)
                bound[rows] = _enclose(cells, low[rows], high[rows], corners[rows], midpoints[rows])
        bound[~np.isfinite(bound)] = np.inf
        return bound

    def exhausted(self, vertex_error, tolerance):
        """Every future estimate retains this corner and its outward allowance."""
        return (
            self.floor > tolerance
            or np.nextafter(vertex_error + _PAD * vertex_error, np.inf) > tolerance
        )
