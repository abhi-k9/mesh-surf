"""Continuous broad and narrow phase for nonlocal spline contacts."""

from copy import copy
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations_with_replacement
from weakref import ref

import numpy as np

from ._adjacency import shared_boundary
from ._collision_witness import CollisionWitness, closest
from ._index_query import box_test, plane_test, segment_test, select, sphere_test
from ._intersect import _candidates, _Tree
from ._mesh_bounds import mesh_layout
from ._motion import bind_check, preview
from ._spatial import (
    SurfaceBox,
    cage_bounds,
    common_frame,
    control_bounds,
    count,
    roots,
    selection,
)
from ._support import WindowIndex, sector
from ._sweep import Sweep, checked_range, sweeps
from ._sweep_time import clip, times, witness_support


@dataclass(frozen=True)
class CollisionIssue:
    """A pair whose paths could not be separated."""

    first: SurfaceBox
    second: SurfaceBox
    interval: tuple[float, float]
    reason: str


@dataclass(frozen=True)
class CollisionCheck:
    """Numerical separation results for the selected motion and pair scope."""

    unresolved: tuple[CollisionIssue, ...]
    pairs_checked: int
    truncated: bool
    tolerance: float
    witnesses: tuple[CollisionWitness, ...]
    probes: int
    affected_only: bool
    include_neighbors: bool
    obstacle_charts: tuple[int, ...] | None
    _plan: object = field(init=False, default=None, repr=False, compare=False)

    _obstacle: object = field(repr=False, compare=False)
    _revision: object = field(repr=False, compare=False)
    _partner: object = field(repr=False, compare=False)

    @property
    def self_query(self):
        return self._obstacle is None

    @property
    def paired(self):
        return self._partner is not None

    def covers(self, move, other=None):
        """Whether this result applies to the supplied current move or pair."""
        if self.paired:
            if other is None or self._partner() is not other or other.stale:
                return False
        elif other is not None:
            return False
        return (
            self._plan is not None
            and self._plan() is move
            and not move.stale
            and (
                self.self_query
                or (self._obstacle() is not None and self._obstacle()._revision is self._revision)
            )
        )

    @property
    def earliest_witness(self):
        """Earliest measured sample. Earlier undetected contact is possible."""
        return min(self.witnesses, key=lambda w: w.fraction, default=None)

    @property
    def first_possible(self):
        """Lower bound on first possible contact, or None after full separation."""
        if self.truncated:
            return 0.0
        return min(
            (item.interval[0] for group in (self.unresolved, self.witnesses) for item in group),
            default=None,
        )

    @property
    def clear(self):
        """True if all included paths have been separated."""
        return not self.truncated and not self.unresolved and not self.witnesses


def _split(a, b, depth):
    # Spend refinement on the larger spatial footprint, ignoring travel.
    def size(p):
        return max(p.start.size, p.end.size) if p.start.depth < depth else -1

    if a is b:
        return list(combinations_with_replacement(a.children, 2)) if size(a) >= 0 else ()
    for p in sorted((a, b), key=size, reverse=True):
        if size(p) >= 0 and p.children:
            return [(c, b) if p is a else (a, c) for c in p.children]
    return ()


def _partition(parts):
    # sweeps reuses the original endpoint only outside the edit support.
    changed, fixed = [], []
    for p in parts:
        (fixed if p.start is p.end else changed).append(p)
    return changed, fixed


class CollisionIndex:
    """Reusable stationary obstacle bounds tied to one surface revision."""

    @checked_range
    def __init__(self, surface, *, charts=None):
        self._build(surface, charts, None)

    @classmethod
    @checked_range
    def _fixture(cls, surface, frame):
        index = cls.__new__(cls)
        index._build(surface, None, frame)
        return index

    def _build(self, surface, charts, frame):
        chosen = selection(surface, charts)
        self._charts = None if chosen is None else tuple(chosen)
        self._surface = surface
        self._revision = surface._revision
        self._frame = surface._origin if frame is None else frame
        self._cells = {
            (p.source.chart, p.cell): p for p in roots(surface, self._charts, frame=self._frame)
        }
        self._tree = _Tree([Sweep(p, p) for p in self._cells.values()])

    @property
    def cell_count(self):
        """Number of stored native rectangles before adaptive subdivision."""
        return len(self._cells)

    @property
    def charts(self):
        return self._charts

    @checked_range
    def bounds(self):
        """World-space boxes in the native order of the indexed charts."""
        if self.stale:
            raise ValueError("stale collision index")
        return tuple(p.box(self._frame) for p in self._cells.values())

    @checked_range
    def box_candidates(self, lower, upper, *, tolerance=0.0, max_candidates=None):
        """Return native boxes overlapping a closed world-space selection."""
        return select(
            self, box_test(lower, upper, distance_option(tolerance, "tolerance")), max_candidates
        )

    @checked_range
    def sphere_candidates(self, center, radius, *, max_candidates=None):
        """Native boxes meeting a closed world sphere, including tangencies."""
        return select(self, sphere_test(center, distance_option(radius, "radius")), max_candidates)

    @checked_range
    def plane_candidates(self, normal, offset, *, tolerance=0.0, max_candidates=None):
        """Native boxes meeting normal dot X + offset = 0 within tolerance."""
        return select(
            self,
            plane_test(normal, offset, distance_option(tolerance, "tolerance")),
            max_candidates,
        )

    @checked_range
    def segment_candidates(self, start, end, *, tolerance=0.0, max_candidates=None):
        """Native boxes overlapping a segment, padded along each world axis."""
        return select(
            self, segment_test(start, end, distance_option(tolerance, "tolerance")), max_candidates
        )

    def covers(self, surface):
        """Whether the snapshot covers the entire current surface."""
        return (
            self._surface is surface
            and not self.stale
            and (self.charts is None or len(self.charts) == len(surface._topology.faces))
        )

    @staticmethod
    def _local(root, cache):
        if root not in cache:
            piece = copy(root.start)
            cache[root] = Sweep(piece, piece)
        return cache[root]

    @property
    def stale(self):
        return self._surface._revision is not self._revision


def _indexed_parts(move, frame, index):
    """Rebuild touched sectors and query the stationary tree for all others."""
    support = WindowIndex(move._owner, move.affected_windows())
    # Dormant nested profiles can change the dyadic partition. Other
    # edits retain every original root, including central LR cells.
    nested = [
        key
        for key in support.sectors
        if any(d.lr is None and len(d.handles) > 1 for d in move._owner._in_cell.get(key, ()))
    ]
    stable = True
    if nested:
        end = preview(move)
        stable = all(
            (key[0], cell) in index._cells
            for key in nested
            for cell, _ in mesh_layout(move._owner, key, end)[1]
        )
    parts, fixed = _partition(
        sweeps(move, frame, local=True, snapshot=index._cells if stable else None, support=support)
    )

    def replaced(b):
        f = b.source.chart
        return support.touches(f, b.cell) if stable else sector(f, b.cell) in support.sectors

    # For a stable layout each moving start is a distinct indexed leaf.
    if stable and len(parts) == index.cell_count:
        return parts, fixed, None
    return parts, fixed, replaced


def _indexed_pairs(move, frame, tol, index):
    parts, fixed, replaced = _indexed_parts(move, frame, index)
    if not parts:
        return
    tree = _Tree(parts)
    yield from _candidates(tree, tree, tol)
    if fixed:
        yield from _candidates(tree, _Tree(fixed), tol)
    if replaced is None:
        return
    cache = {}
    for a, b in _candidates(tree, index._tree, tol):
        if not replaced(b):
            yield a, index._local(b, cache)


def _pairs(move, frame, tol, affected_only, against, partner, index, self_index):
    if self_index is not None:
        yield from _indexed_pairs(move, frame, tol, self_index)
        return
    if against is not None:
        if move.stale or (partner is not None and partner.stale):
            raise ValueError("stale point move")

        # The positive basis keeps every site inside the control hull,
        # including all intermediate fixed-weight positions.
        def envelope(plan):
            x = cage_bounds(plan._owner, frame)
            if not plan._updates:
                return x.lo, x.hi
            y = control_bounds((h for _, h in plan._updates), plan._owner._origin - frame)
            return np.minimum(x.lo, y.lo), np.maximum(x.hi, y.hi)

        low, high = envelope(move)
        if index is not None:
            bottom, top = index._tree.lower, index._tree.upper
        elif partner is None:
            bounds = cage_bounds(against, frame)
            bottom, top = bounds.lo, bounds.hi
        else:
            bottom, top = envelope(partner)
        if np.any(low - top > tol) or np.any(bottom - high > tol):
            return
    parts = sweeps(move, frame, moving_only=affected_only and against is not None)
    changed, fixed = _partition(parts) if affected_only and against is None else (list(parts), [])
    if changed:
        tree = _Tree(changed)
        if partner is not None:
            yield from _candidates(tree, _Tree(list(sweeps(partner, frame))), tol)
            return
        if index is not None:
            # Keep adaptive descendants query-local, even over many drags.
            cache = {}
            for a, b in _candidates(tree, index._tree, tol):
                yield a, index._local(b, cache)
            return
        if against is not None:
            fixed_tree = _Tree([Sweep(p, p) for p in roots(against, frame=frame)])
            yield from _candidates(tree, fixed_tree, tol)
            return
        yield from _candidates(tree, tree, tol)
        if fixed:
            yield from _candidates(tree, _Tree(fixed), tol)


def distance_option(value, name):
    message = f"{name} must be a finite nonnegative distance"
    if np.ndim(value) or np.iscomplexobj(value):
        raise ValueError(message)
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(message) from exc
    if number < 0 or not np.isfinite(number):
        raise ValueError(message)
    return number


def validate_scope(move, affected_only, against, self_index):
    if not isinstance(affected_only, (bool, np.bool_)):
        raise TypeError("affected_only must be boolean")
    if self_index is not None:
        if not isinstance(self_index, CollisionIndex):
            raise TypeError("expected a CollisionIndex for self_index")
        if not affected_only or against is not None:
            raise ValueError("self_index requires an affected_only self query")
        if self_index.stale:
            raise ValueError("stale self collision index")
        if not self_index.covers(move._owner):
            raise ValueError("self_index must cover the entire current surface")


def resolve_target(move, against):
    if move.stale:
        raise ValueError("stale point move")
    if against is None:
        return None, None, move._owner._origin
    index = against if isinstance(against, CollisionIndex) else None
    if index is not None:
        if index.stale:
            raise ValueError("stale collision index")
        against = index._surface
    selection(against, None)
    if against is move._owner:
        raise ValueError("omit against for a self query")
    frame = index._frame if index is not None else common_frame(move._owner, against)
    return against, index, frame


@checked_range
def check_collisions(
    move,
    tolerance,
    max_pairs,
    max_depth,
    max_probes,
    affected_only,
    against,
    partner=None,
    include_neighbors=False,
    time_depth=0,
    self_index=None,
):
    tol = distance_option(tolerance, "tolerance")
    budget = count(max_pairs, "max_pairs")
    depth = count(max_depth, "max_depth")
    against, index, frame = resolve_target(move, against)
    if not isinstance(include_neighbors, (bool, np.bool_)):
        raise TypeError("include_neighbors must be boolean")
    if include_neighbors and against is not None:
        raise ValueError("include_neighbors only applies to self queries")
    time_depth = count(time_depth, "time_depth")
    if time_depth and not include_neighbors:
        raise ValueError("time_depth requires include_neighbors")
    validate_scope(move, affected_only, against, self_index)
    limit = count(max_probes, "max_probes")
    probes = 0
    witnesses = []
    issues = []
    checked = 0

    # A moving sector often participates in several joins over the
    # same time span. Retain a bounded set only during this query.
    @lru_cache(maxsize=24)
    def section(part, interval):
        return part.cone(interval)

    def result(truncated):
        return bind_check(
            move,
            CollisionCheck(
                tuple(issues),
                checked,
                truncated,
                tol,
                tuple(witnesses),
                probes,
                affected_only,
                include_neighbors,
                index.charts if index is not None else None,
                ref(against) if against is not None else None,
                getattr(against, "_revision", None),
                ref(partner) if partner is not None else None,
            ),
        )

    if affected_only and not move._updates:
        return result(False)

    for a, b in _pairs(move, frame, tol, affected_only, against, partner, index, self_index):
        if (
            against is None
            and not include_neighbors
            and (a is b or shared_boundary(a.start, b.start, topology_only=True) is not None)
        ):
            continue
        pending = [(a, b, (0.0, 1.0), 0)]
        while pending:
            a, b, parent, level = pending.pop()
            if checked >= budget:
                return result(True)
            checked += 1
            shared = None
            if include_neighbors:
                shared = (
                    shared_boundary(a, b)
                    if parent == (0.0, 1.0)
                    else shared_boundary(section(a, parent), section(b, parent))
                )
            if shared is True:
                continue
            if shared is False and level < time_depth:
                lo, hi = parent
                mid = (lo + hi) * 0.5
                if lo < mid < hi:
                    pending.extend([(a, b, (mid, hi), level + 1), (a, b, (lo, mid), level + 1)])
                    continue
            interval = parent if shared is False else times(a, b, tol, parent)
            if interval is None:
                continue
            if shared is None and probes < limit:
                probes += 1
                hit = closest(a, b, interval, tol)
                if hit.contact.distance <= tol:
                    witnesses.append(hit)
                    continue
                interval = clip(interval, [witness_support(a, b, hit)], tol)
                if interval is None:
                    continue
            children = _split(a, b, depth)
            if children:
                pending.extend((x, y, interval, level) for x, y in reversed(children))
            else:
                reason = "interior" if a is b else "join" if shared is False else "separation"
                issues.append(CollisionIssue(a.box(frame), b.box(frame), interval, reason))
    return result(False)
