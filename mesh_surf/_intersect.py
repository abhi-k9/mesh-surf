"""Broad-phase spatial search and bounded two-surface contact queries."""

from dataclasses import dataclass
from itertools import combinations_with_replacement

import numpy as np

from ._adjacency import shared_boundary
from ._spatial import _EPS, SurfaceBox, cage_bounds, count, roots, selection


@dataclass(frozen=True)
class SurfaceSite:
    chart: int | None
    uv: tuple[float, float]
    point: tuple[float, float, float]


@dataclass(frozen=True)
class Contact:
    """Two evaluated sites within the requested model-space tolerance."""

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

    def __init__(self, items):
        self.lower = np.minimum.reduce([p.lower for p in items])
        self.upper = np.maximum.reduce([p.upper for p in items])
        self.size = len(items)
        if self.size == 1:
            self.piece = items[0]
        else:
            axis = np.argmax(self.upper - self.lower)
            items.sort(key=lambda p: 0.5 * p.lower[axis] + 0.5 * p.upper[axis])
            mid = len(items) // 2
            self.left, self.right = _Tree(items[:mid]), _Tree(items[mid:])


def _overlap(a, b, tol):
    return not (np.any(a.lower - b.upper > tol) or np.any(b.lower - a.upper > tol))


def _candidates(a, b, tol):
    if not _overlap(a, b, tol):
        return
    if a.size == b.size == 1:
        yield a.piece, b.piece
    elif a is b:
        for first, second in combinations_with_replacement((a.left, a.right), 2):
            yield from _candidates(first, second, tol)
    elif a.size >= b.size:
        yield from _candidates(a.left, b, tol)
        yield from _candidates(a.right, b, tol)
    else:
        yield from _candidates(a, b.left, tol)
        yield from _candidates(a, b.right, tol)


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


def _eval(p, x):
    # Use derivatives from inside this rectangle at a repeated knot.
    u, v = x
    side = ("-" if u == p.cell.u1 else "+") + ("-" if v == p.cell.v1 else "+")
    s = p.source
    args = () if s.chart is None else (s.chart,)
    return s.surface._evaluate(*args, u, v, side, 1)


def _step(jacobian, residual, x):
    """Minimum-norm linearized correction on the free coordinates."""
    free = np.ones(4, dtype=bool)
    step = np.zeros(4)
    for _ in range(4):
        step[free] = np.linalg.lstsq(jacobian[:, free], residual, rcond=None)[0]
        blocked = ((x == 0) & (step < 0)) | ((x == 1) & (step > 0))
        if not np.any(blocked):
            break
        free[blocked] = False
        step[blocked] = 0
    return step


def _solve(a, b, tol):
    """Find a witness by damped Gauss-Newton in two unit squares.

    No conclusion about separation follows from stalling or rank loss.
    """
    bounds = np.array([a.cell, b.cell]).reshape(4, 2)
    lo, hi = bounds.T
    span = hi - lo
    x = np.full(4, 0.5)

    def evaluate(x):
        uv = np.clip(np.where(x == 1, hi, lo + span * x), lo, hi)
        p, du, dv = _eval(a, uv[:2])
        q, ds, dt = _eval(b, uv[2:])
        matrix = np.column_stack((du, dv, -ds, -dt)) * span
        return np.hypot.reduce(p - q), uv, p, q, matrix

    state = evaluate(x)
    for iteration in range(29):
        distance, uv, p, q, matrix = state
        if distance <= tol:
            return Contact(
                SurfaceSite(a.source.chart, tuple(map(float, uv[:2])), tuple(map(float, p))),
                SurfaceSite(b.source.chart, tuple(map(float, uv[2:])), tuple(map(float, q))),
                float(distance),
            )
        if iteration == 28 or not np.isfinite(matrix).all():
            return None
        try:
            step = _step(matrix, q - p, x)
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


def _split(a, b, depth):
    """Split the larger piece first and keep unordered self pairs unique."""
    if a is b:
        if a.depth < depth:
            return list(combinations_with_replacement(a.children, 2))
        return []
    for p in sorted((a, b), key=lambda x: -x.size):
        if p.depth < depth and p.children:
            if p is a:
                return [(c, b) for c in p.children]
            return [(a, c) for c in p.children]
    return []


def _initial_pairs(first, second, left, right, tol):
    """A single tree for self queries keeps overlapping selections unique."""
    if second is not first:
        a, b = cage_bounds(first), cage_bounds(second)
        if np.any(a.lo - b.hi > tol) or np.any(b.lo - a.hi > tol):
            return
        yield from _candidates(
            _Tree(list(roots(first, left))), _Tree(list(roots(second, right))), tol
        )
        return

    def selected(a, b):
        return (left is None or a.source.chart in left) and (
            right is None or b.source.chart in right
        )

    charts = None if left is None or right is None else left | right
    tree = _Tree(list(roots(first, charts)))
    for a, b in _candidates(tree, tree, tol):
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
):
    """Search two splines for contact, or one spline for self-intersections.

    Returns numerical witnesses, not intersection curves. Omit second for a
    self query. Only distinct parameter sites can witness self-contact.
    Chart selections are sequences of mesh chart IDs, each defaulting to
    the complete surface, including on self queries. max_depth is per
    initial piece and max_pairs limits the number of narrow-phase pairs.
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
    contacts = {}
    unresolved = []
    checked = 0
    for pair in _initial_pairs(first, second, left, right, tol):
        pending = [pair]
        while pending:
            a, b = pending.pop()
            if not _overlap(a, b, tol):
                continue
            if checked >= budget:
                return IntersectionReport(
                    tuple(contacts.values()), tuple(unresolved), checked, True
                )
            checked += 1
            shared = shared_boundary(a, b) if first is second else None
            if shared is True or (shared is None and _apart(a, b, tol)):
                continue
            if shared is None:
                hit = _solve(a, b, tol)
                if hit is not None:
                    contacts[hit.first, hit.second] = hit
                    continue
            children = _split(a, b, depth)
            if children:
                pending.extend(reversed(children))
            else:
                unresolved.append((a.box, b.box))
    return IntersectionReport(tuple(contacts.values()), tuple(unresolved), checked, False)
