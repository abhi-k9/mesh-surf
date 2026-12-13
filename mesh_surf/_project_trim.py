"""Closest-point estimates on selected regions of editable rational splines."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ._closest_step import length, solve
from ._projection_domain import domains
from ._shell import _freeze
from ._solid_query import SolidQuery, _model_points
from ._spatial import count
from ._trace import _positive
from ._trace_domain import _sites
from ._trim import TrimmedSurface

_PAIRS = 8192


@dataclass(frozen=True, eq=False)
class TrimProjection:
    """Read-only results in input order. Distances and residuals are unsigned.

    sources indexes the supplied views. Charts are -1 on panels. A converged
    local solve does not certify a global minimum or the original cut curve.
    Distance is measured before rounding closest to world coordinates. At
    large offsets it can be more precise than subtracting closest from the query.
    """

    closest: np.ndarray
    distance: np.ndarray
    sources: np.ndarray
    charts: np.ndarray
    regions: np.ndarray
    uv: np.ndarray
    on_boundary: np.ndarray
    residual: np.ndarray
    iterations: np.ndarray
    converged: np.ndarray


def _seed(seed, shape):
    if seed is None:
        return None
    if not isinstance(seed, SolidQuery):
        raise TypeError("seed must be a SolidQuery")
    if (
        seed.uv is None
        or seed.uv.shape != shape + (2,)
        or not np.isfinite(seed.uv).all()
        or any(a is None or a.shape != shape for a in (seed.sources, seed.charts, seed.regions))
    ):
        raise ValueError("seed needs matching source UVs from an assembled shell")
    return (seed.sources.ravel(), seed.charts.ravel(), seed.regions.ravel(), seed.uv.reshape(-1, 2))


def _incidence(tri, uv):
    """Allow for rounding at shared edges, including interpolated seed UVs."""
    side = tri[:, [1, 2, 0]] - tri
    delta = uv[:, None] - tri
    slack = 32 * np.finfo(float).eps * np.maximum(abs(tri).max(axis=1), np.ptp(tri, axis=1))
    area = side[:, :, 0] * delta[:, :, 1] - side[:, :, 1] * delta[:, :, 0]
    eps = np.sum(abs(side) * slack[:, None, ::-1], axis=2)
    return (area >= -eps).all(axis=1), (abs(area) <= eps).any(axis=1)


def _starts(domain, source, rows, q, seed, seen):
    """Match by native address, including both triangles of a shared edge."""
    if seed is None:
        return np.empty(0, dtype=np.intp)
    sources, charts, regions, uv = seed
    matches = np.flatnonzero(
        (sources[q] == source) & (charts[q] == domain.chart) & (regions[q] == domain.regions[rows])
    )
    if not len(matches):
        return matches
    inside, _ = _incidence(domain.triangles[rows[matches]], uv[q[matches]])
    matches = matches[inside]
    seen[q[matches]] = True
    return matches


def _pairs(n, m):
    """Bound both dimensions of the point/triangle work array."""
    for first in range(0, m, _PAIRS):
        ids = np.arange(first, min(m, first + _PAIRS))
        size = _PAIRS // len(ids)
        for j in range(0, n, size):
            q = np.arange(j, min(n, j + size))
            yield np.repeat(q, len(ids)), np.tile(ids, len(q))


def _candidates(domain, source, points, distance, seed, seen):
    for q, rows in _pairs(len(points), len(domain.regions)):
        initial = _starts(domain, source, rows, q, seed, seen)
        p = points[q]
        lower = length(np.maximum(0, np.maximum(domain.lower[rows] - p, p - domain.upper[rows])))
        # Every sample is feasible. Never use a chord as an upper bound.
        d = length(domain.xyz[rows] - p[:, None])
        best = np.argmin(d, axis=1)
        local = q - q[0]
        upper = distance[q[0] : q[-1] + 1].copy()
        np.minimum.at(upper, local, d[np.arange(len(d)), best])
        keep = np.flatnonzero(lower <= upper[local])
        if not len(keep):
            continue
        picks = [keep]
        starts = [domain.samples[rows[keep], best[keep]]]
        # A second, interior start can escape a singular or stationary corner.
        center = keep[best[keep] != 3]
        picks.append(center)
        starts.append(domain.samples[rows[center], 3])
        if len(initial):
            picks.append(initial)
            k = rows[initial]
            starts.append(np.clip(seed[3][q[initial]], domain.low[k], domain.high[k]))
        selected = np.concatenate(picks)
        yield q[selected], rows[selected], np.concatenate(starts)


def _check_neighbors(view, atlas, charts, uv, ids, points, residual, tolerance):
    """A minimum on one triangle may admit descent in a neighboring one."""
    sites = defaultdict(list)
    for i in ids:
        chart = int(charts[i])
        if chart == -1:
            sites[chart].append((i, uv[i]))
        else:
            for other, xy in _sites(view.surface, chart, *uv[i], True):
                sites[other].append((i, xy))
    for chart, group in sites.items():
        if chart not in atlas:
            continue
        domain = atlas[chart]
        indices, params = zip(*group)
        indices, params = np.asarray(indices), np.asarray(params)
        for q, k in _pairs(len(indices), len(domain.regions)):
            inside, _ = _incidence(domain.triangles[k], params[q])
            if inside.any():
                rows = k[inside]
                owners = indices[q[inside]]
                x = np.clip(params[q[inside]], domain.low[rows], domain.high[rows])
                _, error, _ = solve(domain, rows, points[owners], x, tolerance, 0)
                np.maximum.at(residual, owners, error)


def _winners(q, distance, error, best, residual, tolerance):
    """Stable tie order across sources, charts and repeated starts."""
    order = np.lexsort((error > tolerance, distance, q))
    i = order[np.r_[True, np.diff(q[order]) != 0]]
    previous = best[q[i]]
    wins = (distance[i] < previous) | (
        (distance[i] == previous) & (error[i] <= tolerance) & (residual[q[i]] > tolerance)
    )
    return i[wins]


def project_trimmed(views, points, *, seed=None, tolerance=1e-10, max_iterations=24, depth=None):
    """Project model-space points (...,3) onto one or more TrimmedSurface views.

    Supply the corresponding query_solid result as an optional extra start.
    Keep the same source order as assemble_shell. The solve uses analytic
    derivatives on the selected closed UV polygons. By default, subdivide
    cells with wide tangent bounds up to three times. A numeric depth (0 to 4)
    instead requests uniform subdivision of each native cell.
    Check converged and residual before using a returned address.
    """
    views, origins = _views(views)
    points = _model_points(points)
    best = _project(views, points, seed, tolerance, max_iterations, depth)
    return TrimProjection(**_results(origins, best, points.shape[:-1]))


def _views(views):
    views = (views,) if isinstance(views, TrimmedSurface) else tuple(views)
    if not views or not all(isinstance(v, TrimmedSurface) for v in views):
        raise TypeError("expected one or more TrimmedSurface views")
    for view in views:
        view._check()
    return views, np.array([v.surface._origin for v in views])


def _results(origins, best, shape, **extra):
    """Restore world XYZ once, after all distance and residual calculations."""
    fields = {**vars(best), **extra}
    fields["closest"] = origins[best.sources] + best.closest
    return {k: _freeze(a.reshape(shape + a.shape[1:])) for k, a in fields.items()}


def _project(views, points, seed, tolerance, max_iterations, depth, *, atlases=None):
    """Flat writable search state. Each closest XYZ is local to its winning source."""
    tolerance = _positive(tolerance, "tolerance")
    limit = count(max_iterations, "max_iterations")
    if depth is not None:
        depth = count(depth, "depth")
        if depth > 4:
            raise ValueError("depth must be at most 4")
    shape = points.shape[:-1]
    points = points.reshape(-1, 3)
    n = len(points)
    seed = _seed(seed, shape)
    seen = np.zeros(n, dtype=bool)
    closest = np.empty_like(points)
    distance = np.full(n, np.inf)
    sources = np.full(n, -1, dtype=np.intp)
    edge = np.zeros(n, dtype=bool)
    charts, regions, iterations = (np.empty_like(sources) for _ in range(3))
    uv = np.empty((n, 2))
    boundary = np.empty(n, dtype=bool)
    residual = np.full(n, np.inf)
    for source, view in enumerate(views):
        if not n:
            break
        local = points - view.surface._origin
        atlas = {}
        if atlases is not None:
            atlases.append(atlas)
        for domain in domains(view, depth, retain=atlases is not None):
            atlas[domain.chart] = domain
            for q, rows, start in _candidates(domain, source, local, distance, seed, seen):
                xyz, error, steps = solve(domain, rows, local[q], start, tolerance, limit)
                d = length(xyz - local[q])
                i = _winners(q, d, error, distance, residual, tolerance)
                if len(i):
                    ids = q[i]
                    closest[ids], distance[ids] = xyz[i], d[i]
                    sources[ids], charts[ids] = source, domain.chart
                    regions[ids], uv[ids] = domain.regions[rows[i]], start[i]
                    residual[ids], iterations[ids] = error[i], steps[i]
                    _, edge[ids] = _incidence(domain.triangles[rows[i]], start[i])
            ids = np.flatnonzero((sources == source) & (charts == domain.chart))
            if len(ids):
                if not view.contains(*domain.args, *uv[ids].T).all():
                    raise ArithmeticError(
                        "projection leaves the retained trim at parameter precision"
                    )
                boundary[ids] = view.on_boundary(*domain.args, *uv[ids].T)
        verify = np.flatnonzero((sources == source) & edge & (residual <= tolerance))
        _check_neighbors(view, atlas, charts, uv, verify, local, residual, tolerance)
    if seed is not None and not seen.all():
        raise ValueError("seed source, chart, region or UV is outside the supplied views")
    if not np.isfinite(distance).all():
        raise ValueError("projection outside floating-point range")

    return TrimProjection(
        closest,
        distance,
        sources,
        charts,
        regions,
        uv,
        boundary,
        residual,
        iterations,
        residual <= tolerance,
    )
