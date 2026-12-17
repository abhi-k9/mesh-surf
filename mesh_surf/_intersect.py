"""Broad-phase spatial search and bounded two-surface contact queries."""

from dataclasses import dataclass
from itertools import combinations_with_replacement
from math import fsum

import numpy as np

from ._adjacency import shared_boundary
from ._isolate import Isolation
from ._spatial import (
    _EPS,
    SurfaceBox,
    cage_bounds,
    common_frame,
    count,
    roots,
    selection,
)


@dataclass(frozen=True)
class SurfaceSite:
    chart: int | None
    uv: tuple[float, float]
    point: tuple[float, float, float]


@dataclass(frozen=True)
class Contact:
    """Two evaluated sites within the requested model-space tolerance.

    Distance is computed before adding the world translations to the sites. The two world-space points
    may lose precision when the model is far from the origin.
    """

    first: SurfaceSite
    second: SurfaceSite
    distance: float


@dataclass(frozen=True)
class IntersectionReport:
    """Witnesses and undecided box pairs. Results are snapshots of the query."""

    contacts: tuple[Contact, ...]
    unresolved: tuple[tuple[SurfaceBox, SurfaceBox], ...]
    pairs_checked: int
    truncated: bool

    @property
    def clear(self):
        """All pairs excluded, with no contacts, undecided pairs or budget stop."""
        return not (self.contacts or self.unresolved or self.truncated)


class _Tree:
    """Balanced median tree used only for the initial piece pairs."""

    __slots__ = ("left", "lower", "piece", "right", "size", "upper")

    def __init__(self, items):
        self.size = len(items)
        if self.size == 1:
            self.piece = items[0]
            self.lower, self.upper = self.piece.lower, self.piece.upper
        else:
            if self.size == 2:
                a, b = items
                self.lower = np.minimum(a.lower, b.lower)
                self.upper = np.maximum(a.upper, b.upper)
            else:
                lows = np.asarray([p.lower for p in items])
                highs = np.asarray([p.upper for p in items])
                self.lower = lows.min(axis=0)
                self.upper = highs.max(axis=0)
            axis = np.argmax(self.upper - self.lower)
            if self.size >= 64:
                centers = 0.5 * lows[:, axis] + 0.5 * highs[:, axis]
                items = [items[i] for i in np.argsort(centers, kind="stable")]
            else:
                items = sorted(items, key=lambda p: 0.5 * p.lower[axis] + 0.5 * p.upper[axis])
            mid = len(items) // 2
            self.left, self.right = _Tree(items[:mid]), _Tree(items[mid:])


def _overlap(a, b, tol):
    for axis in range(3):
        if a.lower[axis] - b.upper[axis] > tol or b.lower[axis] - a.upper[axis] > tol:
            return False
    return True


def _candidates(a, b, tol):
    """Keep the recursive visit order so work caps remain reproducible."""
    pending = [(a, b)]
    while pending:
        a, b = pending.pop()
        if a is not b and not _overlap(a, b, tol):
            continue
        if a.size == b.size == 1:
            yield a.piece, b.piece
        elif a is b:
            pending.extend(((a.right, a.right), (a.left, a.right), (a.left, a.left)))
        elif a.size >= b.size:
            pending.extend(((a.right, b), (a.left, b)))
        else:
            pending.extend(((a, b.right), (a, b.left)))


def _axes(a, b):
    for part in (a, b):
        if part.normal is not None:
            yield part.normal
    # In-plane axes perpendicular to each edge direction are effective
    # for skew cells whose model-axis boxes overlap near a join.
    for part in (a, b):
        if part.normal is None:
            continue
        for tangent in (part.du, part.dv):
            axis = np.cross(part.normal, tangent.lo + tangent.hi)
            norm = np.hypot.reduce(axis)
            if norm > _EPS:
                yield axis / norm


def _apart(a, b, tol):
    """One separating axis suffices if the full projected bounds have a gap."""
    threshold = tol + _EPS * max(a.size, b.size)
    for n in _axes(a, b):
        low, high = a.projection(n, a.lower)
        bottom, top = b.projection(n, a.lower)
        if max(bottom - high, low - top) > threshold:
            return True
    return False


def _side(p, uv):
    """Take one-sided derivatives from inside this piece at repeated knots."""
    u, v = uv
    return ("-" if u == p.cell.u1 else "+") + ("-" if v == p.cell.v1 else "+")


def _site(surface, chart, uv, local):
    """Round only the reported XYZ, using the original surface's translation."""
    return SurfaceSite(chart, tuple(map(float, uv)), tuple(map(float, surface._origin + local)))


def _delta(first, second, p, q):
    """Subtract positions given relative to their respective surface origins.

    Sum all four terms together. Forming either world position first can
    erase a clearance, as can rounding a large difference of origins first.
    """
    if first is second:
        return p - q
    a, b = first._origin, second._origin
    return np.array([fsum((a[i], -b[i], p[i], -q[i])) for i in range(3)])


def _eval(p, x, order=1):
    """One-sided jet in this surface's own coordinates, before translation."""
    u, v = x
    side = _side(p, x)
    s = p.source
    args = () if s.chart is None else (s.chart,)
    return s.surface._evaluate(*args, u, v, side, order, local=True)


def _step(jacobian, residual, x, fixed=None):
    """Minimum-norm linearized correction on the free coordinates."""
    free = np.ones(len(x), dtype=bool)
    if fixed is not None:
        free[fixed[0]] = False
    step = np.zeros(len(x))
    for _ in range(len(x)):
        step[free] = np.linalg.lstsq(jacobian[:, free], residual, rcond=None)[0]
        blocked = ((x == 0) & (step < 0)) | ((x == 1) & (step > 0))
        if not np.any(blocked):
            break
        free[blocked] = False
        step[blocked] = 0
    return step


def _solve(a, b, tol, fixed=None):
    """Find a witness by damped Gauss-Newton in two unit squares.

    No conclusion about separation follows from stalling or rank loss.
    """
    bounds = np.array([a.cell, b.cell]).reshape(4, 2)
    lo, hi = bounds.T
    span = hi - lo
    x = np.full(4, 0.5)
    if fixed is not None:
        x[fixed[0]] = fixed[1]

    def evaluate(x):
        uv = np.clip(np.where(x == 1, hi, lo + span * x), lo, hi)
        p, du, dv = _eval(a, uv[:2])
        q, ds, dt = _eval(b, uv[2:])
        matrix = np.column_stack((du, dv, -ds, -dt)) * span
        delta = _delta(b.source.surface, a.source.surface, q, p)
        return np.hypot.reduce(delta), uv, p, q, matrix, delta

    state = evaluate(x)
    for iteration in range(29):
        distance, uv, p, q, matrix, delta = state
        if distance <= tol:
            return Contact(
                _site(a.source.surface, a.source.chart, uv[:2], p),
                _site(b.source.surface, b.source.chart, uv[2:], q),
                float(distance),
            )
        if iteration == 28 or not np.isfinite(matrix).all():
            return None
        try:
            step = _step(matrix, delta, x, fixed)
        except np.linalg.LinAlgError:
            return None
        if not np.isfinite(step).all():
            return None
        for _ in range(6):
            trial = np.clip(x + step, 0.0, 1.0)
            if np.array_equal(trial, x):
                return None
            new = evaluate(trial)
            if new[0] < distance:
                x, state = trial, new
                break
            step *= 0.5
        else:
            return None
    return None


def _split(a, b, depth, *, isolate=False, shared=False):
    """Prioritize wide tangent cones for isolation, spatial size otherwise."""

    def children(p):
        if p.depth >= depth:
            return ()
        # Distinct charts can fold back across an edge even if both
        # tangents normal to the edge are constant on their own charts.
        if not isolate or (shared and a.source.chart != b.source.chart):
            return p.children
        if shared and not p.isolation_children:
            return p.children
        return p.isolation_children

    if a is b:
        return list(combinations_with_replacement(children(a), 2))

    def priority(p):
        return max(p.variation) if isolate and not shared else p.size

    for p in sorted((a, b), key=priority, reverse=True):
        parts = children(p)
        if parts:
            return [(c, b) for c in parts] if p is a else [(a, c) for c in parts]
    return []


def _inspect(a, b, tol, depth, isolate):
    """Return witnesses and remaining work for topologically distinct sites.

    None means the pair is resolved. An empty list means subdivision could
    not proceed and the pair must be retained even when there are hits.
    """
    test = Isolation(a, b, tol) if isolate else None
    ambiguous = test is not None and not test.single
    hits = []
    # Preserve an initial witness even if the budget runs out before any
    # children are visited. Skip redundant solves at ambiguous interior nodes.
    children = _split(a, b, depth, isolate=True) if ambiguous else None
    if children and (a.depth or b.depth):
        return hits, children

    hit = _solve(a, b, tol)
    if hit is not None:
        hits.append(hit)
        if not ambiguous:
            return hits, None
    if children is None:
        children = _split(a, b, depth)
    if test is not None and not children:
        # A branch can leave and reenter the box. Seed transverse boundary
        # hits separately, while preserving uncertainty about other arcs.
        for face in test.transverse_faces():
            hit = _solve(a, b, tol, fixed=face)
            if hit is not None:
                hits.append(hit)
                if not ambiguous:
                    return hits, None
    return hits, children


def _initial_pairs(first, second, left, right, tol, frame, second_order):
    """A single tree for self queries keeps overlapping selections unique."""

    def tree(surface, charts):
        return _Tree(list(roots(surface, charts, second_order=second_order, frame=frame)))

    if second is not first:
        a, b = cage_bounds(first, frame), cage_bounds(second, frame)
        if np.any(a.lo - b.hi > tol) or np.any(b.lo - a.hi > tol):
            return
        yield from _candidates(tree(first, left), tree(second, right), tol)
        return

    def selected(a, b):
        return (left is None or a.source.chart in left) and (
            right is None or b.source.chart in right
        )

    charts = None if left is None or right is None else left | right
    shared = tree(first, charts)
    for a, b in _candidates(shared, shared, tol):
        if selected(a, b):
            yield a, b
        elif selected(b, a):
            yield b, a


def intersections(
    first,
    second=None,
    *,
    tolerance=1e-8,
    max_depth=5,
    max_pairs=20000,
    first_charts=None,
    second_charts=None,
    isolate=False,
):
    """Search two splines for contact, or one spline for self-intersections.

    Returns numerical witnesses, not intersection curves. Omit second for a
    self query. Only distinct parameter sites can witness self-contact.
    Chart selections are sequences of mesh chart IDs, each defaulting to
    the complete surface, including on self queries. max_depth is per
    initial piece and max_pairs limits the number of narrow-phase pairs.
    Positions and unresolved boxes use world coordinates. Contact distances
    and tolerance checks precede the final rounding of world positions.

    With isolate=True, subdivide past the first witness until a sufficient
    test limits each pair to one connected intersection or the search
    stalls. Unresolved pairs may then contain contacts. This test concerns
    the exact position equation, not connectedness of a clearance band.
    """
    if not isinstance(isolate, (bool, np.bool_)):
        raise TypeError("isolate must be a boolean")
    contacts = {}

    def inspect(a, b, tol, depth):
        hits, children = _inspect(a, b, tol, depth, isolate)
        for hit in hits:
            contacts[hit.first, hit.second] = hit
        return children

    result = _search(
        first,
        second,
        tolerance,
        max_depth,
        max_pairs,
        first_charts,
        second_charts,
        inspect,
        isolate=isolate,
    )
    return IntersectionReport(tuple(contacts.values()), *result)


def _search(
    first,
    second,
    tolerance,
    max_depth,
    max_pairs,
    first_charts,
    second_charts,
    inspect,
    *,
    isolate,
    second_order=False,
    diagonal=None,
):
    """Visit distinct candidate pairs with a common budget and self-site policy.

    The inspector returns None for a resolved pair, new pairs to visit, or
    an empty sequence when resolution or subdivision could not proceed.
    """
    if np.ndim(tolerance):
        raise ValueError("tolerance must be a finite nonnegative distance")
    tol = float(tolerance)
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("tolerance must be a finite nonnegative distance")
    depth = count(max_depth, "max_depth")
    budget = count(max_pairs, "max_pairs")
    if second is None:
        second = first
    left = selection(first, first_charts)
    right = selection(second, second_charts)
    unresolved = []
    checked = 0
    frame = common_frame(first, second)
    for pair in _initial_pairs(first, second, left, right, tol, frame, second_order):
        pending = [pair]
        while pending:
            a, b = pending.pop()
            if not _overlap(a, b, tol):
                continue
            if checked >= budget:
                return tuple(unresolved), checked, True
            checked += 1
            if diagonal is not None and a is b and a.depth == 0:
                diagonal(a, tol)
            shared = shared_boundary(a, b) if first is second else None
            if shared is True or (shared is None and _apart(a, b, tol)):
                continue
            if shared is False:
                children = _split(a, b, depth, isolate=isolate, shared=True)
            else:
                children = inspect(a, b, tol, depth)
                if children is None:
                    continue
            if children:
                pending.extend(reversed(children))
            else:
                unresolved.append((a.box(frame), b.box(frame)))
    return tuple(unresolved), checked, False
