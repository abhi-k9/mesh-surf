"""Adaptive paired sampling in the original graph's chart-pair spans."""

from dataclasses import dataclass, replace
from itertools import pairwise

import numpy as np

from ._continuation import correct, length
from ._trace_domain import Domain


@dataclass(frozen=True)
class TrimSyncIssue:
    """A failed synchronization check, with distances in model units.

    gap and error are measured separation and interpolation error. The
    two bounds are available for segments checked in bounded mode.
    side names the affected input, when known. mesh_reason records the
    underlying trim failure. normal_turn measures rotation along a seam,
    normal_error the largest sampled facet deviation, both in radians.
    normal_triangle gives the UV corners of the triangle containing the
    largest sample, in normal_chart (-1 for panels) and normal_region.
    """

    reason: str
    edge: int | None = None
    chord: int | None = None
    gap: float | None = None
    error: float | None = None
    gap_bound: float | None = None
    chord_bound: float | None = None
    side: str | None = None
    mesh_reason: str | None = None
    normal_turn: float | None = None
    normal_error: float | None = None
    normal_chart: int | None = None
    normal_region: int | None = None
    normal_triangle: tuple[tuple[float, float], ...] | None = None
    normal_bound: float | None = None


class SyncFailure(Exception):
    """Abort before exposing a partial weld."""

    def __init__(self, reason, *args, **details):
        self.issue = TrimSyncIssue(reason, *args, **details)
        super().__init__(reason)


_T = np.linspace(0, 1, 5)[None, :, None]


def samples(surface, chart, starts, ends, *, frame, t=_T):
    """Evaluate paired UV chords at the same fractions in the shared frame."""
    a, b = np.asarray(starts)[:, None], np.asarray(ends)[:, None]
    # Keep roundoff on a constant axis from moving a probe off its knot.
    uv = np.clip((1 - t) * a + t * b, np.minimum(a, b), np.maximum(a, b))
    args = () if chart is None else (chart,)
    local = surface._evaluate(*args, *uv.transpose(2, 0, 1), "++", 0, local=True)[0]
    return local + (surface._origin - frame)


def measure(a, b):
    """Separation of paired traces and error against a common straight edge."""
    gap = np.hypot.reduce(a - b, axis=2)
    centers = a + 0.5 * (b - a)
    start, end = centers[:, 0], centers[:, -1]
    return gap, chord_errors(a, b, start, end), start, end


def chord_errors(a, b, start, end, *, t=_T):
    """Compare both traces with the chosen shared endpoints in the same frame."""
    straight = (1 - t) * start[:, None] + t * end[:, None]
    return np.maximum(np.hypot.reduce(a - straight, axis=2), np.hypot.reduce(b - straight, axis=2))


def _midpoint(domain, a, b, p, q, tol):
    """Correct a UV predictor in the plane bisecting the model chord."""
    delta = q - p
    size = length(delta)
    if size == 0:
        return None
    direction = delta / size
    target = p + 0.5 * delta
    left = np.array(a.first.uv + a.second.uv)
    right = np.array(b.first.uv + b.second.uv)
    seed = left + 0.5 * (right - left)
    scale = np.max(abs(target))
    precision = min(0.25 * tol, max(32 * np.finfo(float).eps * scale, 1e-6 * tol))
    trial = correct(domain, seed, precision, plane=(direction, target))
    if trial is None or isinstance(trial.frame, str):
        return None
    # Guard against branch jumps to nearby sheets, stalled progress and
    # reversing UV corrections.
    if abs(trial.frame.tangent @ direction) < 0.8 or length(trial.point - target) > 0.5 * size:
        return None
    for part in (slice(0, 2), slice(2, 4)):
        step = ((right - left) / domain.span)[part]
        move = ((trial.x - left) / domain.span)[part]
        if not 0 < step @ move < step @ step or length(move - 0.5 * step) > 0.75 * length(step):
            return None
    return trial.contact


def _turn(surface, chart, uv):
    """Screen the rotation between endpoint normals before fixing a chord."""
    a, b = uv[:-1], uv[1:]
    args = () if chart is None else (chart,)
    result = np.empty((len(a), 2, 3))
    for j, (p, q) in enumerate(((a, b), (b, a))):
        code = 2 * (q[:, 0] < p[:, 0]) + (q[:, 1] < p[:, 1])
        for i, side in enumerate(("++", "+-", "-+", "--")):
            rows = np.flatnonzero(code == i)
            if len(rows):
                result[rows, j] = surface.normal(*args, *p[rows].T, side=side)
    x, y = result.transpose(1, 0, 2)
    return np.arctan2(np.hypot.reduce(np.cross(x, y), axis=1), np.sum(x * y, axis=1))


def _span(surfaces, sites, edge, offset, limits, remaining, bounds, normal_tolerance):
    gap_tol, chord_tol, depth = limits
    charts = sites[0].first.chart, sites[0].second.chart
    domain = Domain(surfaces, charts)
    level = 0
    while True:
        values, paths, turns = [], [], []
        for surface, chart, side in zip(surfaces, charts, ("first", "second"), strict=True):
            uv = np.array([getattr(site, side).uv for site in sites])
            if normal_tolerance is not None:
                turns.append(_turn(surface, chart, uv))
            if bounds is not None:
                paths.append(np.stack((uv[:-1], uv[1:]), axis=1))
            values.append(samples(surface, chart, uv[:-1], uv[1:], frame=domain.origin))
        gap, error, start, end = measure(*values)
        # Graph vertices are fixed. Moving one in isolation could disconnect
        # another incident edge, a neighboring chart or a boundary endpoint.
        invalid = (gap[:, ::4] > gap_tol) | (error[:, ::4] > chord_tol)
        if invalid.any():
            i, j = np.argwhere(invalid)[0]
            raise SyncFailure(
                "vertex_gap", edge, offset + int(i), float(gap[i, 4 * j]), float(error[i, 4 * j])
            )
        upper = None
        measured = np.column_stack((gap.max(axis=1), error.max(axis=1)))
        if bounds is not None:
            keys = tuple(-1 if c is None else c for c in charts)
            endpoints = (np.stack((start, end), axis=1) + domain.origin) - domain.origin
            error = chord_errors(*values, endpoints[:, 0], endpoints[:, 1])
            fixed = np.column_stack((gap[:, ::4].max(axis=1), error[:, ::4].max(axis=1)))
            # An already rounded endpoint survives every subsequent split.
            invalid = fixed[:, 1] > min(gap_tol, chord_tol)
            if invalid.any():
                i = int(np.flatnonzero(invalid)[0])
                raise SyncFailure(
                    "position_precision", edge, offset + i, float(fixed[i, 0]), float(fixed[i, 1])
                )
            upper, measured, floor = bounds.enclose(keys, paths, gap, error, endpoints, limits[:2])
            exhausted = (np.nextafter(fixed + floor, np.inf) > limits[:2]).any(axis=1)
            if exhausted.any():
                i = int(np.flatnonzero(exhausted)[0])
                raise SyncFailure(
                    "bound_precision",
                    edge,
                    offset + i,
                    *map(float, measured[i]),
                    *map(float, upper[i]),
                )
        tested = measured if upper is None else upper
        bad = (tested > limits[:2]).any(axis=1)
        if turns:
            bad |= np.maximum(*turns) > normal_tolerance
        if not bad.any():
            return sites
        count = int(bad.sum())
        issue = "depth_limit" if level == depth else "segment_limit" if count > remaining else None
        refined = [sites[0]]
        for i, (a, b) in enumerate(pairwise(sites)):
            if bad[i]:
                mid = (
                    None
                    if issue
                    else _midpoint(domain, a, b, start[i], end[i], min(gap_tol, chord_tol))
                )
                if mid is None:
                    side = turn = None
                    if turns:
                        peak = int(turns[1][i] > turns[0][i])
                        if turns[peak][i] > normal_tolerance:
                            side = ("first", "second")[peak]
                            turn = float(turns[peak][i])
                    raise SyncFailure(
                        issue or "correction",
                        edge,
                        offset + i,
                        *map(float, measured[i]),
                        *(() if upper is None else map(float, upper[i])),
                        side=side,
                        normal_turn=turn,
                    )
                refined.append(mid)
            refined.append(b)
        sites = tuple(refined)
        remaining -= count
        level += 1


def refine_graph(surfaces, graph, shared, limits, budget, bounds=None, *, normal_tolerance=None):
    """Only replace synchronized edges. Preserve endpoints and span changes."""
    edges = list(graph.edges)
    total = sum(len(s) - 1 for i in shared for s in edges[i].spans)
    if total > budget:
        raise SyncFailure("segment_limit")
    initial = total
    for i in shared:
        spans = []
        offset = 0
        for sites in edges[i].spans:
            new = _span(
                surfaces, sites, i, offset, limits, budget - total, bounds, normal_tolerance
            )
            total += len(new) - len(sites)
            offset += len(new) - 1
            spans.append(new)
        edges[i] = replace(edges[i], spans=tuple(spans))
    return graph if total == initial else replace(graph, edges=tuple(edges))
