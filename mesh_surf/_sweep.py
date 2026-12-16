"""Continuous spatial bounds for straight, fixed-weight cage edits."""

from functools import cached_property

import numpy as np

from ._motion import preview
from ._spatial import SurfaceBox, roots


class Sweep:
    """Matched native regions at the two ends of a control segment."""

    def __init__(self, start, end):
        if start.cell != end.cell or start.source.chart != end.source.chart:
            raise ValueError("inconsistent motion cells")
        self.start, self.end = start, end
        self.lower = np.minimum(start.lower, end.lower)
        self.upper = np.maximum(start.upper, end.upper)

    @cached_property
    def children(self):
        return tuple(
            Sweep(x, y) for x, y in zip(self.start.children, self.end.children, strict=True)
        )

    def box(self, frame):
        return SurfaceBox(
            self.start.source.chart,
            self.start.cell,
            tuple(map(float, np.nextafter(self.lower + frame, -np.inf))),
            tuple(map(float, np.nextafter(self.upper + frame, np.inf))),
        )


def sweeps(move, frame):
    if move.stale:
        raise ValueError("stale point move")
    a, b = move._owner, preview(move)
    old = roots(a, frame=frame, overlay=b)
    new = roots(b, frame=frame, overlay=a)
    # Nested profiles can be activated in opposite orders at the two ends.
    by_region = {(p.source.chart, p.cell): p for p in new}
    for p in old:
        yield Sweep(p, by_region.pop((p.source.chart, p.cell)))
    if by_region:
        raise ValueError("unmatched motion cells")
