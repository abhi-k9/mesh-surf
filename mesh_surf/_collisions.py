"""Continuous broad and narrow phase for nonlocal spline contacts."""

from dataclasses import dataclass

import numpy as np

from ._adjacency import shared_boundary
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

    @property
    def clear(self):
        """True if all included paths have been separated."""
        return not self.truncated and not self.unresolved


def check_collisions(move, tolerance, max_pairs):
    if (
        np.ndim(tolerance)
        or np.iscomplexobj(tolerance)
        or not np.isfinite(float(tolerance))
        or float(tolerance) < 0
    ):
        raise ValueError("tolerance must be a finite nonnegative distance")
    tol = float(tolerance)
    budget = count(max_pairs, "max_pairs")
    frame = move._owner._origin
    tree = _Tree(list(sweeps(move, frame)))
    issues = []
    checked = 0
    for a, b in _candidates(tree, tree, tol):
        if a is b or shared_boundary(a.start, b.start) is not None:
            continue
        if checked >= budget:
            return CollisionCheck(tuple(issues), checked, True, tol)
        checked += 1
        interval = times(a, b, tol)
        if interval is not None:
            issues.append(CollisionIssue(a.box(frame), b.box(frame), interval))
    return CollisionCheck(tuple(issues), checked, False, tol)
