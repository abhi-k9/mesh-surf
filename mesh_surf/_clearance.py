"""Bounds on closest approach over two complete spline trajectories."""

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count as sequence
from math import inf, isfinite

from ._adjacency import shared_boundary
from ._collision_witness import CollisionWitness, closest
from ._collisions import CollisionIndex, _split
from ._intersect import _Tree
from ._spatial import common_frame, count, roots, selection
from ._sweep import Sweep, sweeps
from ._sweep_time import box_distance, path_distance


@dataclass(frozen=True)
class ClearanceBounds:
    """The minimum distance lies between lower and the best measured upper."""

    lower: float
    upper: float
    witness: CollisionWitness | None
    pairs_checked: int
    truncated: bool
    max_gap: float
    obstacle_charts: tuple[int, ...] | None
    self_query: bool

    @property
    def empty(self):
        """True when no disjoint native cell pairs exist."""
        return self.self_query and self.lower == inf and not self.truncated

    @property
    def converged(self):
        return self.gap <= self.max_gap

    @property
    def gap(self):
        return 0.0 if self.empty else self.upper - self.lower


def clearance(move, other, partner, max_pairs, max_depth, max_gap):
    depth = count(max_depth, "max_depth")
    target = float(max_gap)
    if not isfinite(target) or target < 0:
        raise ValueError("max_gap must be finite and nonnegative")
    index = other if isinstance(other, CollisionIndex) else None
    if index is not None:
        if index.stale:
            raise ValueError("stale collision index")
        other = index._surface
    self_query = other is None
    if not self_query:
        selection(other, None)
    if move._owner is other:
        raise ValueError("expected two distinct surfaces")
    budget = count(max_pairs, "max_pairs")
    frame = (
        move._owner._origin
        if self_query
        else (index._frame if index is not None else common_frame(move._owner, other))
    )
    first = _Tree(list(sweeps(move, frame)))
    cache = {}
    if self_query:
        second = first
    elif index is not None:
        second = index._tree
    else:
        parts = (
            list(sweeps(partner, frame))
            if partner is not None
            else [Sweep(p, p) for p in roots(other, frame=frame)]
        )
        second = _Tree(parts)
    heap = []
    serial = sequence()
    upper = lower = inf
    witness = None
    checked = 0
    truncated = False

    def push(a, b, parent=0.0):
        lb = max(parent, box_distance(a, b))
        if lb < upper:
            heappush(heap, (lb, next(serial), a, b))

    push(first, second)
    while heap:
        lb, _, a, b = heappop(heap)
        if upper - lb <= target:
            lower = min(lower, lb)
            break
        if checked >= budget:
            lower = min(lower, lb)
            truncated = True
            break
        if isinstance(a, _Tree) and (a.size > 1 or b.size > 1):
            if a is b:
                push(a.left, a.left)
                push(a.left, a.right)
                push(a.right, a.right)
            elif a.size >= b.size:
                push(a.left, b)
                push(a.right, b)
            else:
                push(a, b.left)
                push(a, b.right)
            continue
        if isinstance(a, _Tree):
            a, b = a.piece, b.piece
            if index is not None:
                b = index._local(b, cache)
            if self_query and shared_boundary(a.start, b.start, topology_only=True) is not None:
                continue
        checked += 1
        lb = max(lb, path_distance(a, b))
        if upper - lb <= target:
            lower = min(lower, lb)
            continue
        sample = closest(a, b)
        if sample.contact.distance < upper:
            upper = sample.contact.distance
            witness = sample
        children = _split(a, b, depth) if upper - lb > target else ()
        if children:
            for x, y in children:
                push(x, y, lb)
        else:
            lower = min(lower, lb)
    return ClearanceBounds(
        min(lower, upper),
        upper,
        witness,
        checked,
        truncated,
        target,
        index.charts if index is not None else None,
        self_query,
    )
