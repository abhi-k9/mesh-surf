"""Bounds on closest approach over two complete spline trajectories."""

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count as sequence
from math import inf

from ._adjacency import shared_boundary
from ._collision_witness import CollisionWitness, closest
from ._collisions import (
    _indexed_parts,
    _partition,
    _split,
    distance_option,
    resolve_target,
    validate_scope,
)
from ._intersect import _Tree
from ._spatial import count, roots
from ._sweep import Sweep, checked_range, sweeps
from ._sweep_time import box_distance, path_distance, witness_support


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
    affected_only: bool = False

    @property
    def empty(self):
        """True when no disjoint native cell pairs exist."""
        return (self.self_query or self.affected_only) and self.lower == inf and not self.truncated

    def above(self, distance):
        """True only when every selected pair stays strictly beyond distance."""
        return self.lower > distance_option(distance, "distance")

    def within(self, distance):
        """True only when a measured site pair reaches the given distance."""
        limit = distance_option(distance, "distance")
        return self.witness is not None and self.upper <= limit

    @property
    def converged(self):
        return self.gap <= self.max_gap

    @property
    def gap(self):
        return 0.0 if self.empty else self.upper - self.lower


@checked_range
def clearance(
    move, other, partner, max_pairs, max_depth, max_gap, affected_only=False, self_index=None
):
    depth = count(max_depth, "max_depth")
    target = distance_option(max_gap, "max_gap")
    other, index, frame = resolve_target(move, other)
    if partner is not None and partner.stale:
        raise ValueError("stale point move")
    self_query = other is None
    budget = count(max_pairs, "max_pairs")
    validate_scope(move, affected_only, other, self_index)
    charts = index.charts if index is not None else None
    if affected_only and not move._updates:
        return ClearanceBounds(inf, inf, None, 0, False, target, charts, self_query, True)
    if self_index is not None:
        active, fixed, replaced = _indexed_parts(move, frame, self_index)
    else:
        parts = sweeps(move, frame, moving_only=affected_only and not self_query)
        active, fixed = _partition(parts) if affected_only and self_query else (list(parts), [])
    first = _Tree(active)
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
    if fixed:
        push(first, _Tree(fixed))
    if self_index is not None and replaced is not None:
        push(first, self_index._tree)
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
            if (
                self_index is not None
                and replaced is not None
                and self_index._cells.get((b.source.chart, b.cell)) is b.start
            ):
                if replaced(b):
                    continue
                b = self_index._local(b, cache)
            elif index is not None:
                b = index._local(b, cache)
            if self_query and shared_boundary(a.start, b.start, topology_only=True) is not None:
                continue
        checked += 1
        lb = max(lb, path_distance(a, b, cutoff=upper - target))
        if upper - lb <= target:
            lower = min(lower, lb)
            continue
        sample = closest(a, b)
        if sample.contact.distance < upper:
            upper = sample.contact.distance
            witness = sample
        if upper - lb > target:
            lb = max(lb, min(witness_support(a, b, sample)))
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
        charts,
        self_query,
        affected_only,
    )
