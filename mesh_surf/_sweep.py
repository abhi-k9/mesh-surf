"""Continuous spatial bounds for straight, fixed-weight cage edits."""

from copy import copy
from functools import cached_property, wraps
from types import SimpleNamespace

import numpy as np

from ._bounds import Bounds
from ._motion import preview
from ._pole import generators
from ._spatial import _EPS, SurfaceBox, roots
from ._support import WindowIndex, panel_ids
from .panel import SplinePanel


def checked_range(query):
    """Prevent invalid interval arithmetic from excluding a candidate."""

    @wraps(query)
    def checked(*args, **kwargs):
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                return query(*args, **kwargs)
        except (FloatingPointError, OverflowError) as exc:
            raise ValueError("swept geometry exceeds floating-point range") from exc

    return checked


class _Section:
    """Subinterval tangent cones with optional polynomial endpoint nets."""

    def __init__(self, sweep, interval, du, dv):
        self.source, self.cell = sweep.source, sweep.cell
        self.du, self.dv = du, dv
        self._sweep = sweep
        self._interval = interval

    def _at(self, t):
        parts = tuple((cell, (1 - t) * a + t * b) for cell, a, b in self._sweep.direction_pairs)
        return SimpleNamespace(
            polynomial=parts[0][1] if len(parts) == 1 else None, direction_parts=parts
        )

    @cached_property
    def start(self):
        return self._at(self._interval[0])

    @cached_property
    def end(self):
        return self._at(self._interval[1])

    @cached_property
    def chord_cone(self):
        if not self.start.direction_parts or not self.end.direction_parts:
            return self

        def field(axis, original):
            rays = [
                generators(net, axis)
                for p in (self.start, self.end)
                for _, net in p.direction_parts
            ]
            if any(r is None for r in rays):
                return original
            return Bounds(*(np.vstack(z) for z in zip(*rays)))

        return SimpleNamespace(
            source=self.source, cell=self.cell, du=field(0, self.du), dv=field(1, self.dv)
        )


class Sweep:
    """Matched native regions at the two ends of a control segment."""

    def __init__(self, start, end):
        if start.cell != end.cell or start.source.chart != end.source.chart:
            raise ValueError("inconsistent motion cells")
        self.start, self.end = start, end
        if start is end:
            self.lower, self.upper = start.lower, start.upper
        else:
            self.lower = np.minimum(start.lower, end.lower)
            self.upper = np.maximum(start.upper, end.upper)

    @property
    def source(self):
        return self.start.source

    @property
    def cell(self):
        return self.start.cell

    @cached_property
    def du(self):
        return _generators(self.start.du, self.end.du)

    @cached_property
    def dv(self):
        return _generators(self.start.dv, self.end.dv)

    @cached_property
    def chord_cone(self):
        """Every intermediate partial is in the positive endpoint cone."""
        first, last = self.start.chord_cone, self.end.chord_cone
        if first is self.start and last is self.end:
            return self

        def combine(a, b):
            return Bounds(np.vstack((a.lo, b.lo)), np.vstack((a.hi, b.hi)))

        return SimpleNamespace(
            source=self.source,
            cell=self.cell,
            du=combine(first.du, last.du),
            dv=combine(first.dv, last.dv),
        )

    @cached_property
    def direction_pairs(self):
        return self.start.paired_parts(self.end)

    def cone(self, interval):
        """Tangent generators restricted to a closed fraction interval."""
        if interval == (0.0, 1.0):
            return self

        def tangent(g, axis):
            # The stored tangents enclose W*S_u and W*S_v, normalized
            # independently. Restore their relative magnitudes before mixing.
            x, y = self.start.scales[axis], self.end.scales[axis]
            common = max(x, y)
            if not common > 0:
                return g
            t = np.asarray(interval)
            matrix = np.column_stack(((1 - t) * (x / common), t * (y / common)))
            return Bounds(matrix @ g.lo - _EPS, matrix @ g.hi + _EPS)

        return _Section(self, interval, tangent(self.du, 0), tangent(self.dv, 1))

    @cached_property
    def children(self):
        return tuple(
            Sweep(x, y) for x, y in zip(self.start.children, self.end.children, strict=True)
        )

    def box(self, frame, interval=(0.0, 1.0)):
        low, high = self.lower, self.upper
        if interval != (0.0, 1.0) and self.start is not self.end:
            # At a fixed UV site the trajectory is affine in time.
            def interpolate(a, b, sign):
                x, y = ((1 - t) * a + t * b for t in interval)
                pad = _EPS * np.maximum(abs(a), abs(b))
                return np.minimum(x, y) - pad if sign < 0 else np.maximum(x, y) + pad

            low = np.maximum(low, interpolate(self.start.lower, self.end.lower, -1))
            high = np.minimum(high, interpolate(self.start.upper, self.end.upper, 1))
        return SurfaceBox(
            self.start.source.chart,
            self.start.cell,
            tuple(map(float, np.nextafter(low + frame, -np.inf))),
            tuple(map(float, np.nextafter(high + frame, np.inf))),
        )


def time_range(interval):
    """Closed normalized drag interval, including a single instant."""
    if np.iscomplexobj(interval):
        raise ValueError("expected two real drag fractions")
    a = np.asarray(interval, dtype=float)
    if a.shape != (2,) or not 0 <= a[0] <= a[1] <= 1:
        raise ValueError("expected 0 <= start <= end <= 1")
    return tuple(map(float, a))


def _generators(a, b):
    # S_u(t) is affine in t, so each intermediate tangent is a positive
    # combination of the two independently normalized endpoint generators.
    if a is b:
        shape = (2, *a.lo.shape)
        return Bounds(np.broadcast_to(a.lo, shape), np.broadcast_to(a.hi, shape))
    return Bounds(np.stack((a.lo, b.lo)), np.stack((a.hi, b.hi)))


def sweeps(move, frame, *, moving_only=False, local=False, snapshot=None, support=None):
    if move.stale:
        raise ValueError("stale point move")
    a, b = move._owner, preview(move)
    if isinstance(a, SplinePanel):
        ids = panel_ids(a, (key for key, _ in move._updates))
        if snapshot is not None:
            for end in roots(b, frame=frame, panel_ids=ids):
                yield Sweep(copy(snapshot[None, end.cell]), end)
            return
        changed = {a.cells[i] for i in ids}
        it = iter(roots(b, frame=frame, panel_ids=ids))
        for p in roots(a, frame=frame, panel_ids=ids if moving_only or local else None):
            yield Sweep(p, next(it) if p.cell in changed else p)
        return

    if support is None:
        support = WindowIndex(a, move.affected_windows())
    selected = sorted({f for f, _ in support.sectors})
    if snapshot is not None:
        for end in roots(b, selected, frame=frame, overlay=a, support=support):
            yield Sweep(copy(snapshot[end.source.chart, end.cell]), end)
        return
    old = roots(
        a,
        selected if moving_only or local else None,
        frame=frame,
        overlay=b,
        support=support if moving_only else support.whole_sectors() if local else None,
    )
    new = roots(b, selected, frame=frame, overlay=a, support=support)
    # Nested profiles can be activated in opposite orders at the two ends.
    by_region = {(p.source.chart, p.cell): p for p in new}
    for p in old:
        active = support.touches(p.source.chart, p.cell)
        yield Sweep(p, by_region.pop((p.source.chart, p.cell)) if active else p)
    if by_region:
        raise ValueError("unmatched motion cells")
