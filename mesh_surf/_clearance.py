"""Bounds on closest approach over two complete spline trajectories."""

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count as sequence
from math import inf

from ._collision_witness import CollisionWitness, closest
from ._intersect import _Tree
from ._spatial import common_frame, count, roots, selection
from ._sweep import Sweep, sweeps
from ._sweep_time import box_distance


@dataclass(frozen=True)
class ClearanceBounds:
    """The minimum distance lies between lower and the best measured upper."""

    lower: float
    upper: float
    witness: CollisionWitness | None
    pairs_checked: int
    truncated: bool

    @property
    def gap(self):
        return self.upper - self.lower


def clearance(move, other, partner, max_pairs):
    selection(other, None)
    if move._owner is other:
        raise ValueError("expected two distinct surfaces")
    budget = count(max_pairs, "max_pairs")
    frame = common_frame(move._owner, other)
    first = _Tree(list(sweeps(move, frame)))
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

    def push(a, b):
        lb = box_distance(a, b)
        if lb < upper:
            heappush(heap, (lb, next(serial), a, b))

    push(first, second)
    while heap:
        lb, _, a, b = heappop(heap)
        if lb >= upper:
            break
        if checked >= budget:
            lower = min(lower, lb)
            truncated = True
            break
        if a.size > 1 or b.size > 1:
            if a.size >= b.size:
                push(a.left, b)
                push(a.right, b)
            else:
                push(a, b.left)
                push(a, b.right)
            continue
        checked += 1
        sample = closest(a.piece, b.piece)
        if sample.contact.distance < upper:
            upper = sample.contact.distance
            witness = sample
        lower = min(lower, lb)
    return ClearanceBounds(min(lower, upper), upper, witness, checked, truncated)
