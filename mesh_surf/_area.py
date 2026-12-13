"""Model-space area enclosures for rational spline images."""

from dataclasses import dataclass, replace
from functools import partial
from math import fsum

import numpy as np

from . import _centroid, _inertia_bounds
from ._bounds import Bounds
from ._cell_bounds import _PAD, native_cells, overlaps
from ._centered import centered, mean_samples
from ._creases import conform
from ._normal_bounds import _cross_box
from ._normal_cone import _window
from ._spatial import count
from ._tessellate import _coarse, _groups
from ._triangle_split import TriangleLimit
from ._trim import TrimmedSurface
from .spline_mesh import SplineMesh


@dataclass(frozen=True)
class AreaBounds:
    """Numerical area interval in squared model units."""

    lower: float
    upper: float
    elements_checked: int
    reason: str | None = None

    @property
    def converged(self):
        return self.reason is None

    def error_interval(self, area):
        """Bound the absolute difference from a nonnegative numerical area."""
        if np.ndim(area) or not 0 <= float(area) < np.inf:
            raise ValueError("area must be finite and nonnegative")
        area = float(area)
        low = max(0.0, self.lower - area, area - self.upper)
        high = max(self.upper - area, area - self.lower)
        with np.errstate(all="ignore"):
            return float(np.nextafter(low, 0.0)), float(np.nextafter(high, np.inf))

    @property
    def width(self):
        return self.upper - self.lower


def _roots(cells, rect):
    roots = np.concatenate([boxes for boxes, _, _ in cells])
    low = np.maximum(roots[:, ::2], rect[::2])
    high = np.minimum(roots[:, 1::2], rect[1::2])
    boxes = np.stack((low, high), axis=1)
    return boxes[(high > low).all(axis=1)]


def _measure(cells, boxes, center=None, order=0, tri=None):
    """Bound the area density over each rectangle in its unit coordinates."""
    low, high = boxes.transpose(1, 0, 2)
    samples = mean_samples(*center, low, high, tri) if center is not None else None
    positions = _centroid.PositionRange(len(boxes)) if order else None
    spans = high - low
    lower = np.full(len(boxes), np.inf)
    upper = np.full(len(boxes), -np.inf)
    for rows, _, inside, fields in overlaps(cells, low, high, first_only=center is None):
        du, dv = fields[1:3]
        box = _cross_box(du, dv)
        # Combine exponents last. The product of tangent scales may
        # overflow even when the cross product length is representable.
        factors = np.column_stack((du.max_abs().max(axis=1), dv.max_abs().max(axis=1), spans[rows]))
        fractions, exponents = np.frexp(factors)
        scale = fractions.prod(axis=1)
        exponent = exponents.sum(axis=1)
        a = np.hypot.reduce(box.min_abs(), axis=1)
        b = np.hypot.reduce(box.max_abs(), axis=1)
        if order:
            positions.add(
                rows, du, dv, np.ldexp(a * scale, exponent), np.ldexp(b * scale, exponent)
            )
        if center is not None:
            a, b = centered(
                samples,
                rows,
                low[rows],
                high[rows],
                fields,
                box,
                factors,
                inside,
                a,
                b,
            )
        a, b = np.ldexp(a * scale, exponent), np.ldexp(b * scale, exponent)
        a = np.maximum(0, np.nextafter(a, 0))
        b = np.nextafter(b, np.inf)
        np.minimum.at(lower, rows, a)
        np.maximum.at(upper, rows, b)
    good = (lower >= 0) & (upper >= lower) & np.isfinite(upper)
    area = np.column_stack((np.where(good, lower, 0.0), np.where(good, upper, np.inf)))
    return positions.enclose(samples, low, high, area, tri, order) if order else area


def _total(values):
    lo, hi = values.T
    try:
        lower = max(0.0, float(np.nextafter(fsum(lo), -np.inf)))
        upper = float(np.nextafter(fsum(hi), np.inf))
    except OverflowError:
        return 0.0, np.inf
    return lower, upper


def _quarters(boxes):
    lo, hi = boxes.transpose(1, 0, 2)
    mid = 0.5 * lo + 0.5 * hi
    halves = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=bool)
    a = np.where(halves, mid[:, None], lo[:, None])
    b = np.where(halves, hi[:, None], mid[:, None])
    return np.stack((a, b), axis=2).reshape(-1, 2, 2)


def _halves(boxes):
    """Both two-way axis cuts per rectangle in evaluation order."""
    mid = 0.5 * boxes[:, 0] + 0.5 * boxes[:, 1]
    trials = np.broadcast_to(boxes[:, None], (len(boxes), 4, 2, 2)).copy()
    for i in (0, 1):
        trials[:, 2 * i, 1, i] = mid[:, i]
        trials[:, 2 * i + 1, 0, i] = mid[:, i]
    return trials.reshape(-1, 2, 2)


def _triangle_sites(tri):
    """Keep outward UV intervals for true edge midpoints during integration."""
    other = tri[:, [1, 2, 0]]
    mid = tri * 0.5 + other * 0.5
    # Allow a rounding step for the sum and underflow of each half.
    for _ in range(2):
        mid = np.nextafter(mid, np.array([-np.inf, np.inf])[:, None])
    mid = np.clip(mid, np.minimum(tri, other), np.maximum(tri, other))
    return np.concatenate((tri, mid), axis=1)


def _bisect_triangles(tri):
    """Try each opposite-vertex bisection, preserving orientation."""
    sites = _triangle_sites(tri)
    pattern = [[0, 3, 2], [3, 1, 2], [1, 4, 0], [4, 2, 0], [2, 5, 1], [5, 0, 1]]
    return sites[:, pattern].reshape(-1, 3, 2, 2)


def _triangle_children(tri):
    sites = _triangle_sites(tri)
    pattern = [[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]]
    return sites[:, pattern].reshape(-1, 3, 2, 2)


def _triangle_measure(cells, tri, center=None, order=0):
    # Bound the fraction of the UV box occupied by this triangle. The
    # Jacobian interval may include exterior values, but only retained
    # parameter area contributes to the integral.
    lo, hi = tri[:, :, 0].min(axis=1), tri[:, :, 1].max(axis=1)
    spans = hi - lo
    if np.any(spans <= 0):
        raise ValueError("trim triangle collapses in parameter space")
    norm = (tri - lo[:, None, None]) / spans[:, None, None]
    coords = Bounds(norm[:, :, 0] - _PAD, norm[:, :, 1] + _PAD)
    a, b = coords[:, 1] - coords[:, 0], coords[:, 2] - coords[:, 0]
    det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    fraction = np.column_stack((det.min_abs(), det.max_abs())) * 0.5
    result = _measure(cells, np.stack((lo, hi), axis=1), center, order, tri)
    result[:, :2] *= fraction
    return result


def _area_summary(values, checked, previous):
    lo, hi = _total(values)
    if previous is not None:
        lo, hi = max(previous.lower, lo), min(previous.upper, hi)
    if hi < lo:
        raise ArithmeticError("inconsistent numerical area bounds")
    return AreaBounds(lo, hi, checked)


def _area_width(values):
    return values[:, 1] - values[:, 0]


@dataclass(frozen=True)
class _Partition:
    """Active leaves and total work, including discarded directional trials."""

    elements: np.ndarray
    labels: np.ndarray
    values: np.ndarray
    levels: np.ndarray
    checked: int

    @classmethod
    def initial(cls, elements, labels, evaluate, limit):
        n = len(elements)
        if n > limit:
            raise ValueError("max_elements is too small for the initial cells")
        return cls(elements, labels, evaluate(elements, labels), np.zeros(n, dtype=int), n)


def _integrate(state, evaluate, depth, limit, split, summary, priority, done, previous=None):
    trials = 6 if split is _bisect_triangles else 4
    elements, labels = state.elements, state.labels
    values, levels, checked = state.values, state.levels, state.checked
    best = previous

    def finish(reason=None):
        result = best if reason is None else replace(best, reason=reason)
        return result, _Partition(elements, labels, values, levels, checked)

    blocked = False
    while True:
        best = summary(values, checked, best)
        if done(best):
            return finish()
        pending = np.flatnonzero(levels < depth)
        if elements.ndim == 3:
            a, b = elements[pending].transpose(1, 0, 2)
            m = 0.5 * a + 0.5 * b
            available = ((a < m) & (m < b)).sum(axis=1)
            ok = available >= (1 if split is _halves else 2)
            blocked |= not ok.all()
            pending = pending[ok]
            if split is _halves and ok.any() and available[ok].max() == 1:
                # All remaining rectangles have just one usable direction.
                trials = 2
        if not len(pending):
            return finish("parameter_precision" if blocked else "depth_limit")
        capacity = (limit - checked) // (2 if split is _halves else trials)
        if capacity < 1:
            return finish("element_limit")
        widths = priority(values[pending])
        # Prefer the largest contributions to global uncertainty.
        chosen = np.flatnonzero(widths >= widths.max() * 0.25)
        if len(chosen) > capacity:
            chosen = chosen[np.argsort(-widths[chosen], kind="stable")[:capacity]]
        if split is _halves and available[ok][chosen].sum() * 2 > limit - checked:
            chosen = chosen[np.argsort(-widths[chosen], kind="stable")]
            costs = 2 * available[ok][chosen]
            fits = costs.cumsum() <= limit - checked
            if not fits.any():
                # The remaining budget may fit another, one-axis element.
                small = np.flatnonzero(available[ok] == 1)
                if not len(small):
                    return finish("element_limit")
                chosen = small[[widths[small].argmax()]]
            else:
                chosen = chosen[fits]
        rows = pending[chosen]
        children = split(elements[rows])
        if split is _halves and trials == 2:
            usable = (children[:, 0] < children[:, 1]).all(axis=1).reshape(-1, 2).all(axis=1)
            children = children[usable.repeat(2)]
        keep = np.ones(len(elements), dtype=bool)
        keep[rows] = False
        owners = labels[rows].repeat(trials)
        if split is _halves and trials == 4:
            # Exclude both children of each unrepresentable cut.
            usable = (
                (children[:, 0] < children[:, 1]).all(axis=1).reshape(-1, 2).all(axis=1).repeat(2)
            )
            estimates = np.full((len(children), values.shape[1]), np.inf)
            estimates[~usable, 0] = 0.0
            estimates[usable] = evaluate(children[usable], owners[usable])
            checked += int(usable.sum())
        else:
            estimates = evaluate(children, owners)
            checked += len(children)
        repeat = 4
        if split in (_halves, _bisect_triangles):
            # Charge all trial cuts, retaining just the tighter partition.
            widths = priority(estimates).reshape(-1, trials // 2, 2).sum(axis=2)
            choice = widths.argmin(axis=1)
            equal = (widths == widths[:, :1]).all(axis=1)
            choice[equal] = levels[rows[equal]] % (trials // 2)
            if split is _halves and trials == 4:
                allowed = usable.reshape(-1, 4)[:, ::2]
                choice = np.where(allowed.all(axis=1), choice, allowed.argmax(axis=1))
            take = (trials * np.arange(len(rows))[:, None] + 2 * choice[:, None] + [0, 1]).ravel()
            children, owners, estimates = children[take], owners[take], estimates[take]
            repeat = 2
        values = np.concatenate((values[keep], estimates))
        labels = np.concatenate((labels[keep], owners))
        elements = np.concatenate((elements[keep], children))
        levels = np.r_[levels[keep], np.repeat(levels[rows] + 1, repeat)]


def surface_area(
    surface,
    bounds=None,
    *,
    chart=None,
    area_tolerance=None,
    max_depth=8,
    max_elements=100000,
    subdivision="quarters",
    method="range",
):
    """Enclose area over a trim, panel, mesh or one mesh chart in native coordinates.

    Integrates the absolute Jacobian. Overlapping parameter regions count
    with multiplicity. No tessellation or direction of projection is needed.
    """
    return _integral(
        surface, bounds, chart, area_tolerance, max_depth, max_elements, subdivision, method
    )


def surface_centroid(
    surface,
    bounds=None,
    *,
    chart=None,
    tolerance=None,
    max_depth=8,
    max_elements=100000,
    subdivision="quarters",
):
    """Enclose the area centroid. Tolerance limits the widest coordinate interval."""
    return _integral(
        surface,
        bounds,
        chart,
        tolerance,
        max_depth,
        max_elements,
        subdivision,
        "centered",
        order=1,
    )


def surface_inertia(
    surface,
    bounds=None,
    *,
    chart=None,
    about=None,
    density=1.0,
    tolerance=None,
    max_depth=8,
    max_elements=100000,
    subdivision="quarters",
):
    """Bound thin-sheet inertia about the area centroid or a supplied model point."""
    about, density = _inertia_options(about, density)
    return _integral(
        surface,
        bounds,
        chart,
        tolerance,
        max_depth,
        max_elements,
        subdivision,
        "centered",
        order=2,
        about=about,
        density=density,
    )


def _inertia_options(about, density):
    if (
        np.ndim(density)
        or np.iscomplexobj(density)
        or isinstance(density, (bool, np.bool_))
        or not 0 < float(density) < np.inf
    ):
        raise ValueError("density must be positive and finite")
    if about is not None:
        if np.iscomplexobj(about):
            raise ValueError("about must be real")
        about = np.asarray(about, dtype=float)
        if about.shape != (3,) or not np.isfinite(about).all():
            raise ValueError("about must be a finite XYZ vector")
    return about, float(density)


def _integral(
    surface,
    bounds,
    chart,
    area_tolerance,
    max_depth,
    max_elements,
    subdivision,
    method,
    *,
    order=0,
    about=None,
    density=1.0,
):
    if area_tolerance is not None:
        if np.ndim(area_tolerance) or not 0 < float(area_tolerance) < np.inf:
            name = "tolerance" if order else "area_tolerance"
            raise ValueError(f"{name} must be positive and finite")
        area_tolerance = float(area_tolerance)
    depth = count(max_depth, "max_depth")
    limit = count(max_elements, "max_elements")
    source, elements, labels, evaluate, split = _prepare(
        surface, bounds, chart, limit, subdivision, method, order
    )
    surface = source
    summary, priority = _area_summary, _area_width
    if order == 1:
        summary, priority = partial(_centroid.summarize, surface._origin), _centroid.priority
    if order == 2:
        summary, priority = (
            partial(_inertia_bounds.summarize, surface._origin, about, density),
            _inertia_bounds.priority,
        )

    def done(result):
        return area_tolerance is None or result.width <= area_tolerance

    with np.errstate(all="ignore"):
        state = _Partition.initial(elements, labels, evaluate, limit)
        result, _ = _integrate(state, evaluate, depth, limit, split, summary, priority, done)
        return result


@dataclass(frozen=True)
class _Evaluator:
    surface: object
    cells: dict
    order: int
    centered: bool
    trimmed: bool

    def __call__(self, boxes, owners):
        result = np.empty((len(boxes), (2, 8, 20)[self.order]))
        measure = _triangle_measure if self.trimmed else _measure
        for key, group in _groups(owners):
            options = ((self.surface, key), self.order) if self.centered else ()
            for i in range(0, len(group), 512):
                rows = group[i : i + 512]
                result[rows] = measure(self.cells[key], boxes[rows], *options)
        return result


def _prepare(
    surface, bounds, chart, limit, subdivision, method, order, *, previous=None, changed=None
):
    """Construct one native domain and its batched evaluation closure."""
    trimmed = isinstance(surface, TrimmedSurface)
    if subdivision not in ("quarters", "directional"):
        raise ValueError("subdivision must be quarters or directional")
    if method not in ("range", "centered"):
        raise ValueError("method must be range or centered")
    use_center = method == "centered"
    if trimmed:
        if chart is not None or bounds is not None:
            raise ValueError("a trim already selects its domain")
        surface._check()
        try:
            state = _coarse(zip(surface._keep, surface.regions, strict=True), limit)
        except TriangleLimit as exc:
            raise ValueError("max_elements is too small for the trim boundary") from exc
        if use_center:
            try:
                state = conform(surface.surface, state, limit)
            except TriangleLimit:
                # A split is optional. Crossing elements retain the safe
                # range over every incident cell if it cannot fit.
                pass
        _, uv, labels, _ = state
        elements = np.repeat(uv[:, :, None, :], 2, axis=2)
        selected = None if labels[0] == -1 else np.unique(labels)
        surface = surface.surface
    elif isinstance(surface, SplineMesh) and chart is None and bounds is None:
        selected = None
        rect = np.array((0.0, 1.0, 0.0, 1.0))
    else:
        selected, rect = _window(surface, bounds, chart)
    if previous is not None and isinstance(surface, SplineMesh):
        selected = np.unique(changed)
    cells = native_cells(surface, selected, surface._origin, second_order=use_center)
    if not trimmed:
        roots = {key: _roots(group, rect) for key, group in cells.items()}
        labels = np.concatenate(
            [np.full(len(boxes), key, dtype=np.intp) for key, boxes in roots.items()]
        )
        elements = np.concatenate(list(roots.values()))
    if previous is not None:
        cells = {**previous.cells, **cells}
    split = _triangle_children if trimmed else _quarters
    if subdivision == "directional":
        split = _bisect_triangles if trimmed else _halves
    return surface, elements, labels, _Evaluator(surface, cells, order, use_center, trimmed), split
