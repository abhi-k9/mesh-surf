"""Model-space area enclosures for rational spline images."""

from dataclasses import dataclass
from math import fsum

import numpy as np

from ._cell_bounds import native_cells, overlaps
from ._normal_bounds import _cross_box
from ._normal_cone import _window


@dataclass(frozen=True)
class AreaBounds:
    """Numerical area interval in squared model units."""

    lower: float
    upper: float
    elements_checked: int

    @property
    def width(self):
        return self.upper - self.lower


def _roots(cells, rect):
    roots = np.concatenate([boxes for boxes, _, _ in cells])
    low = np.maximum(roots[:, ::2], rect[::2])
    high = np.minimum(roots[:, 1::2], rect[1::2])
    boxes = np.stack((low, high), axis=1)
    return boxes[(high > low).all(axis=1)]


def _measure(cells, boxes):
    """Bound the area density over each rectangle in its unit coordinates."""
    low, high = boxes.transpose(1, 0, 2)
    spans = high - low
    lower = np.full(len(boxes), np.inf)
    upper = np.full(len(boxes), -np.inf)
    for rows, _, _, fields in overlaps(cells, low, high, first_only=True):
        du, dv = fields[1] * spans[rows, :1], fields[2] * spans[rows, 1:]
        box = _cross_box(du, dv)
        scale = du.max_abs().max(axis=1) * dv.max_abs().max(axis=1)
        a = np.hypot.reduce(box.min_abs(), axis=1) * scale
        b = np.hypot.reduce(box.max_abs(), axis=1) * scale
        np.minimum.at(lower, rows, a)
        np.maximum.at(upper, rows, b)
    good = (lower >= 0) & (upper >= lower) & np.isfinite(upper)
    return np.column_stack((np.where(good, lower, 0.0), np.where(good, upper, np.inf)))


def _total(values):
    lo, hi = values.T
    try:
        lower = max(0.0, float(np.nextafter(fsum(lo), -np.inf)))
        upper = float(np.nextafter(fsum(hi), np.inf))
    except OverflowError:
        return 0.0, np.inf
    return lower, upper


def surface_area(surface, bounds=None, *, chart=None):
    """Enclose area over a panel or one mesh chart in native coordinates.

    Integrates the absolute Jacobian. Overlapping parameter regions count
    with multiplicity. No tessellation or direction of projection is needed.
    """
    selected, rect = _window(surface, bounds, chart)
    key = -1 if chart is None else chart
    cells = native_cells(surface, selected, surface._origin, second_order=False)[key]
    roots = _roots(cells, rect)
    with np.errstate(all="ignore"):
        values = np.concatenate(
            [_measure(cells, roots[i : i + 512]) for i in range(0, len(roots), 512)]
        )
        return AreaBounds(*_total(values), len(roots))
