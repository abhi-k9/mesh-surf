"""Normal variation over native UV windows, independent of tessellation."""

from dataclasses import dataclass

import numpy as np

from ._angles import unit_direction
from ._cell_bounds import native_cells
from ._normal_bounds import _enclose, pole_angles
from ._spatial import count, selection
from .panel import SplinePanel


@dataclass(frozen=True)
class NormalCone:
    """An axis and numerical upper angle in radians over a native rectangle."""

    chart: int | None
    bounds: tuple[float, float, float, float]
    axis: tuple[float, float, float]
    half_angle: float
    boxes_checked: int = 1
    budget_exhausted: bool = False
    contains_pole: bool = False

    @property
    def regular(self):
        """True when the interval check separates every tangent cross product from zero."""
        return self.bounded and not self.contains_pole

    @property
    def bounded(self):
        """A finite bound including any specified limiting normals."""
        return bool(np.isfinite(self.half_angle))


def _window(surface, bounds, chart):
    selected = selection(surface, None if chart is None else [chart])
    if isinstance(surface, SplinePanel):
        domain = surface.domain
    else:
        if selected is None:
            raise ValueError("a mesh window requires a chart")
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


def _singular(surface, chart, boxes):
    mask = np.zeros(len(boxes), bool)
    if chart is not None:
        from ._fan import CORNERS

        for k, (x, y) in enumerate(CORNERS):
            if (chart, k) in surface._singular:
                mask |= (boxes[:, x, 0] == x) & (boxes[:, y, 1] == y)
    return mask


def _ordinary(cells, boxes, axes, poles):
    """Skip tangent intervals at known rank-zero sites."""
    if not poles.any():
        return _enclose(cells, boxes, axes)
    result = np.full(len(boxes), np.inf)
    regular = np.logical_not(poles)
    if regular.any():
        result[regular] = _enclose(cells, boxes[regular], axes[regular])
    return result


def _refine_cone(cells, axis, low, high, depth, budget, target, poles=None):
    parents = {}

    def enclose(block, directions):
        if poles is None:
            return _enclose(cells, block, directions)
        result = _ordinary(cells, block, directions, _singular(*poles, block))
        pole_angles(*poles, cells, block, directions, result, parents=parents)
        return result

    boxes = np.array([[low, high]])
    angles = enclose(boxes, axis[None])
    total = 1
    settled = 0.0
    for _ in range(depth):
        lo, hi = boxes.transpose(1, 0, 2)
        mid = 0.5 * lo + 0.5 * hi
        split = (angles > target) & ((lo < mid) & (mid < hi)).all(axis=1)
        settled = max(settled, float(angles[np.logical_not(split)].max(initial=0)))
        if not split.any():
            return settled, total, False
        if total + 4 * int(split.sum()) > budget:
            return max(settled, float(angles.max())), total, True
        # Include both sides of every internal line with exactly matching
        # endpoints. Retain the parent estimate as an independent upper bound.
        offsets = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=bool)
        starts = np.where(offsets, mid[split, None], lo[split, None])
        ends = np.where(offsets, hi[split, None], mid[split, None])
        boxes = np.stack((starts, ends), axis=2).reshape(-1, 2, 2)
        total += len(boxes)
        parent = angles[split].repeat(4)
        for start in range(0, len(boxes), 512):
            rows = slice(start, start + 512)
            axes = np.broadcast_to(axis, (len(boxes[rows]), 3))
            parent[rows] = np.minimum(parent[rows], enclose(boxes[rows], axes))
        angles = parent
    return max(settled, float(angles.max())), total, False


def normal_cone(
    surface,
    bounds=None,
    *,
    chart=None,
    direction=None,
    max_depth=0,
    max_boxes=4096,
    target_angle=0.0,
    allow_poles=False,
):
    """Bound oriented normal deviation from direction or the center normal.

    Supply chart for a mesh. A rectangle touching a knot takes the limit
    from inside it. An interior knot contributes both incident fields.
    """
    depth = count(max_depth, "max_depth")
    budget = count(max_boxes, "max_boxes")
    if budget < 1:
        raise ValueError("max_boxes must be positive")
    if np.ndim(target_angle) or not 0 <= float(target_angle) <= np.pi:
        raise ValueError("target_angle must be in [0, pi]")
    selected, rect = _window(surface, bounds, chart)
    low, high = rect.reshape(2, 2).T
    if direction is None:
        args = () if chart is None else (chart,)
        direction = surface.normal(*args, *(low * 0.5 + high * 0.5))
    axis = unit_direction(direction)
    if not isinstance(allow_poles, (bool, np.bool_)):
        raise TypeError("allow_poles must be boolean")
    pole = bool(_singular(surface, chart, np.array([[low, high]]))[0])
    if pole and not allow_poles:
        return NormalCone(
            chart, tuple(rect.tolist()), tuple(axis.tolist()), np.inf, contains_pole=True
        )
    cells = native_cells(surface, selected, surface._origin, second_order=False)
    key = -1 if chart is None else chart
    with np.errstate(all="ignore"):
        angle, total, limited = _refine_cone(
            cells[key],
            axis,
            low,
            high,
            depth,
            budget,
            float(target_angle),
            (surface, chart) if allow_poles else None,
        )
    return NormalCone(
        chart, tuple(rect.tolist()), tuple(axis.tolist()), angle, total, limited, pole
    )


def normal_cones(surface, windows, *, chart=None, direction=None, allow_poles=False):
    """Single-pass cones for an ordered (N,4) array of native windows.

    All rows share a chart and an optional reference direction. Use
    normal_cone to subdivide individual inconclusive rows.
    """
    if not isinstance(allow_poles, (bool, np.bool_)):
        raise TypeError("allow_poles must be boolean")
    selected, domain = _window(surface, None, chart)
    if np.iscomplexobj(windows):
        raise ValueError("windows must be real")
    rects = np.asarray(windows, dtype=float)
    if rects.ndim != 2 or rects.shape[1] != 4 or not np.isfinite(rects).all():
        raise ValueError("expected finite windows of shape (N,4)")
    lo, hi = rects[:, ::2], rects[:, 1::2]
    if np.any((lo < domain[::2]) | (hi > domain[1::2]) | (hi <= lo)):
        raise ValueError("windows must have positive spans inside the native domain")
    fixed = None if direction is None else unit_direction(direction)
    if not len(rects):
        return ()
    key = -1 if chart is None else chart
    cells = native_cells(surface, selected, surface._origin, second_order=False)[key]
    args = () if chart is None else (chart,)
    result = []
    parents = {}
    for start in range(0, len(lo), 512):
        rows = slice(start, start + 512)
        boxes = np.stack((lo[rows], hi[rows]), axis=1)
        if fixed is None:
            centers = lo[rows] * 0.5 + hi[rows] * 0.5
            axes = surface.normal(*args, *centers.T)
        else:
            axes = np.broadcast_to(fixed, (len(boxes), 3))
        poles = _singular(surface, chart, boxes)
        with np.errstate(all="ignore"):
            angles = _ordinary(cells, boxes, axes, poles)
            if allow_poles:
                pole_angles(surface, chart, cells, boxes, axes, angles, parents=parents)
        result.extend(
            NormalCone(
                chart, tuple(box.tolist()), tuple(axis.tolist()), float(a), contains_pole=bool(pole)
            )
            for box, axis, a, pole in zip(rects[rows], axes, angles, poles, strict=True)
        )
    return tuple(result)
