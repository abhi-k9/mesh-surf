"""Normal variation over native UV windows, independent of tessellation."""

from dataclasses import dataclass

import numpy as np

from ._angles import unit_direction
from ._cell_bounds import native_cells
from ._normal_bounds import _enclose
from ._spatial import selection
from .panel import SplinePanel


@dataclass(frozen=True)
class NormalCone:
    """An axis and numerical upper angle in radians over a native rectangle."""

    chart: int | None
    bounds: tuple[float, float, float, float]
    axis: tuple[float, float, float]
    half_angle: float

    @property
    def regular(self):
        """True when the interval check separates every tangent cross product from zero."""
        return bool(np.isfinite(self.half_angle))


def _window(surface, bounds, chart):
    selected = selection(surface, None if chart is None else [chart])
    if isinstance(surface, SplinePanel):
        domain = surface.domain
    else:
        if selected is None:
            raise ValueError("a mesh cone requires a chart")
        domain = (0.0, 1.0, 0.0, 1.0)
    if np.iscomplexobj(bounds):
        raise ValueError("bounds must be real")
    rect = np.asarray(domain if bounds is None else bounds, dtype=float)
    if rect.shape != (4,) or not np.isfinite(rect).all():
        raise ValueError("expected finite bounds (u0,u1,v0,v1)")
    for i in (0, 2):
        if not domain[i] <= rect[i] < rect[i + 1] <= domain[i + 1]:
            raise ValueError("bounds must have positive spans inside the native domain")
    return selected, rect


def normal_cone(surface, bounds=None, *, chart=None, direction=None):
    """Bound oriented normal deviation from direction or the center normal.

    Supply chart for a mesh. A rectangle touching a knot takes the limit
    from inside it. An interior knot contributes both incident fields.
    """
    selected, rect = _window(surface, bounds, chart)
    low, high = rect.reshape(2, 2).T
    if direction is None:
        args = () if chart is None else (chart,)
        direction = surface.normal(*args, *(low * 0.5 + high * 0.5))
    axis = unit_direction(direction)
    cells = native_cells(surface, selected, surface._origin, second_order=False)
    key = -1 if chart is None else chart
    with np.errstate(all="ignore"):
        angle = _enclose(cells[key], np.array([[low, high]]), axis[None])[0]
    return NormalCone(chart, tuple(rect.tolist()), tuple(axis.tolist()), float(angle))
