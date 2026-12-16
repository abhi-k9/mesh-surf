"""Continuous broad and narrow phase for nonlocal spline contacts."""

from dataclasses import dataclass, field
from weakref import ref

import numpy as np

from ._adjacency import shared_boundary
from ._collision_witness import CollisionWitness, probe
from ._intersect import _candidates, _Tree
from ._spatial import SurfaceBox, count
from ._sweep import sweeps
from ._sweep_time import times


@dataclass(frozen=True)
class CollisionIssue:
    """A pair whose paths could not be separated."""

    first: SurfaceBox
    second: SurfaceBox
    interval: tuple[float, float]


@dataclass(frozen=True)
class CollisionCheck:
    """Self-contact screening across disjoint native regions."""

    unresolved: tuple[CollisionIssue, ...]
    pairs_checked: int
    truncated: bool
    tolerance: float
    witnesses: tuple[CollisionWitness, ...]
    probes: int
    _plan: object = field(repr=False, compare=False)

    def covers(self, move):
        """Whether this result still applies to exactly this move."""
        return self._plan() is move and not move.stale

    @property
    def clear(self):
        """True if all included paths have been separated."""
        return not self.truncated and not self.unresolved and not self.witnesses


def _split(a, b, depth):
    # Spend refinement on the larger spatial footprint, ignoring travel.
    def size(p):
        return max(p.start.size, p.end.size) if p.start.depth < depth else -1

    for p in sorted((a, b), key=size, reverse=True):
        if size(p) >= 0 and p.children:
            return [(c, b) if p is a else (a, c) for c in p.children]
    return ()


def check_collisions(move, tolerance, max_pairs, max_depth, max_probes):
    if (
        np.ndim(tolerance)
        or np.iscomplexobj(tolerance)
        or not np.isfinite(float(tolerance))
        or float(tolerance) < 0
    ):
        raise ValueError("tolerance must be a finite nonnegative distance")
    tol = float(tolerance)
    budget = count(max_pairs, "max_pairs")
    depth = count(max_depth, "max_depth")
    frame = move._owner._origin
    tree = _Tree(list(sweeps(move, frame)))
    limit = count(max_probes, "max_probes")
    probes = 0
    witnesses = []
    issues = []
    checked = 0
    for a, b in _candidates(tree, tree, tol):
        if a is b or shared_boundary(a.start, b.start) is not None:
            continue
        pending = [(a, b, (0.0, 1.0))]
        while pending:
            a, b, parent = pending.pop()
            if checked >= budget:
                return CollisionCheck(
                    tuple(issues), checked, True, tol, tuple(witnesses), probes, ref(move)
                )
            checked += 1
            interval = times(a, b, tol, parent)
            if interval is None:
                continue
            if probes < limit:
                probes += 1
                hit = probe(a, b, interval, tol)
                if hit is not None:
                    witnesses.append(hit)
                    continue
            children = _split(a, b, depth)
            if children:
                pending.extend((x, y, interval) for x, y in reversed(children))
            else:
                issues.append(CollisionIssue(a.box(frame), b.box(frame), interval))
    return CollisionCheck(tuple(issues), checked, False, tol, tuple(witnesses), probes, ref(move))
