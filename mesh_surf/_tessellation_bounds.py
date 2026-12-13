"""Numerical interpolation bounds over a complete UV triangle.

Subtracting an affine function preserves interpolation error. Center the
derivative intervals for a bound that also holds across C0 knots. On a
single smooth cell use the smaller of this and the Taylor remainder.
"""

from collections import defaultdict
from functools import lru_cache

import numpy as np

from ._bezier import rational_jet
from ._bounds import Bounds
from ._mesh_bounds import _restriction, add_details
from ._spatial import _groups as cell_groups

_PAD = 512 * np.finfo(float).eps


def check_bounded(bounded):
    if not isinstance(bounded, (bool, np.bool_)):
        raise TypeError("bounded must be a boolean")


def _transforms(size, spans):
    """Reuse the same one-dimensional restrictions on dyadic strips."""
    return np.stack([_matrix(size, a, b) for a, b in spans])


@lru_cache(maxsize=1024)
def _matrix(size, a, b):
    return _restriction(size - 1, a, b)


def _fields(cell, nets, source, boxes):
    """Enclose all six homogeneous fields on each triangle/cell overlap."""
    n = len(boxes)
    root = np.asarray(cell).reshape(2, 2)
    fractions = (boxes.reshape(n, 2, 2) - root[:, :1]) / (root[:, 1:] - root[:, :1])
    # A positive interval can round to zero at the endpoint in normalized UV.
    low = np.maximum(0, fractions[:, :, 0] - _PAD)
    high = np.minimum(1, fractions[:, :, 1] + _PAD)
    spans = np.stack((low, high), axis=2)
    rows, columns = {}, {}
    fields = {}

    def restrict(net):
        m, k = net.shape[:2]
        if m not in rows:
            rows[m] = _transforms(m, spans[:, 0])
        if k not in columns:
            columns[k] = _transforms(k, spans[:, 1])
        # Restrict the derivative nets directly in the original UV units.
        strip = (rows[m] @ net.reshape(m, -1)).reshape(n, m, k, 4)
        return columns[k][:, None] @ strip

    position = restrict(nets[0, 0])
    w = position[:, 0, 0, 3:]
    anchor = position[:, 0, 0, :3] / np.where(w > 0, w, 1)
    for key, net in nets.items():
        values = position if key == (0, 0) else restrict(net)
        values[..., :3] -= anchor[:, None, None] * values[..., 3:]
        fields[key] = Bounds(values.min(axis=(1, 2)), values.max(axis=(1, 2)))
    if source.details:
        frame = np.broadcast_to(np.eye(3), (n, 3, 3))
        add_details(fields, boxes, anchor, frame, *source.details)
        # Positive rational control weights bound the denominator even when
        # independent detail intervals lose the correlation between terms.
        weights = fields[0, 0].lo[:, 3]
        weights[weights <= 0] = source.weight_floor
    return rational_jet(lambda i, j: fields[i, j], 2)


def _enclose(cells, low, high, corners, midpoints):
    """Enclose the spline minus the stored affine interpolant on each triangle."""
    n = len(low)
    upper = np.full((n, 2, 3), -np.inf)
    lower = np.full_like(upper, np.inf)
    second = np.full((n, 3), np.inf)
    spans = high - low
    scale = np.zeros(n)
    for cell, nets, source in cells:
        a, b, c, d = cell
        rows = np.flatnonzero(
            (low[:, 0] < b) & (high[:, 0] > a) & (low[:, 1] < d) & (high[:, 1] > c)
        )
        if not len(rows):
            continue
        lo = np.maximum(low[rows], (a, c))
        hi = np.minimum(high[rows], (b, d))
        boxes = np.column_stack((lo[:, 0], hi[:, 0], lo[:, 1], hi[:, 1]))
        _, du, dv, uu, uv, vv = _fields(cell, nets, source, boxes)
        for axis, field in enumerate((du, dv)):
            lower[rows, axis] = np.minimum(lower[rows, axis], field.lo)
            upper[rows, axis] = np.maximum(upper[rows, axis], field.hi)
        scale[rows] = np.maximum(scale[rows], source.scale.max())
        # Taylor's linear part cancels. Each barycentric variance is at
        # most span²/4 and the absolute mixed moment obeys Cauchy-Schwarz.
        inside = ((lo == low[rows]) & (hi == high[rows])).all(axis=1)
        # Extreme native units can push second partials or their span
        # factors outside the normal range. Keep the first-order bound there.
        normal = np.finfo(float)
        cell_span = np.array([b - a, d - c])
        if (
            inside.any()
            and (cell_span < np.sqrt(normal.max)).all()
            and (cell_span > np.sqrt(normal.tiny)).all()
        ):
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
        self.cells = defaultdict(list)
        selected = None if charts[0] == -1 else np.unique(charts)
        for source, boxes, fields in cell_groups(surface, selected, True, surface._origin):
            chart = -1 if source.chart is None else source.chart
            for i, cell in enumerate(boxes):
                nets = {k: values[i] for k, values in fields.items()}
                self.cells[chart].append((cell, nets, source))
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
