"""Locate parallel-normal contacts in a spline intersection."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ._coincidence import CoincidentRegion, coincidence, identity_region, same_geometry
from ._intersect import _search, _split
from ._isolate import _monotone
from ._spatial import _EPS, SurfaceBox
from ._tangency import SingularPoint, locate


@dataclass(frozen=True)
class SingularReport:
    """Tangencies, recognized shared areas and undecided parameter pairs."""

    points: tuple[SingularPoint, ...]
    regions: tuple[CoincidentRegion, ...]
    unresolved: tuple[tuple[SurfaceBox, SurfaceBox], ...]
    pairs_checked: int
    truncated: bool


def _same_lines(a, b):
    return (
        a.kind == b.kind
        and len(a.directions) == len(b.directions)
        and all(any(abs(np.dot(u, v)) > 1 - 1e-10 for v in b.directions) for u in a.directions)
    )


def singular_intersections(
    first,
    second=None,
    *,
    tolerance=1e-8,
    max_depth=4,
    max_pairs=20000,
    first_charts=None,
    second_charts=None,
):
    """Search for singular contacts, omitting ordinary transverse crossings.

    Omit second for a self query. A point on two regular sheets may be an
    isolated touch, a branch crossing or a higher-order tangent. Directions
    are candidate unoriented lines. Regions describe positive-area matches.
    Inspect unresolved pairs and truncation even when points were located.
    """
    points, regions = [], []
    seen = defaultdict(list)

    def record(point, a, b):
        # A contact on a subdivision boundary can belong to several leaves.
        # Keep distinct sheet addresses and one-sided branch directions.
        pair = point.contact
        key = (pair.first.chart, pair.second.chart)
        x = np.array(pair.first.uv + pair.second.uv)
        sizes = np.array([a.cell, b.cell]).reshape(4, 2)
        margin = 64 * _EPS * np.maximum(sizes[:, 1] - sizes[:, 0], np.abs(x))
        for y, other in seen[key]:
            if np.all(abs(x - y) <= margin) and _same_lines(point, other):
                return
        seen[key].append((x, point))
        points.append(point)

    def diagonal(p, tol):
        region = identity_region(p, tol)
        if region is not None:
            regions.append(region)

    copies = same_geometry(first, second)
    if copies:
        # Record the common parameter map once per original piece. For
        # distinct parameter sites solve the ordinary self query.
        second = first

    def inspect(a, b, tol, depth):
        if _monotone(a, b).any():
            return None
        if a.depth + b.depth == 0 or a.source.surface is b.source.surface:
            region, complete = coincidence(a, b, tol)
            if region is not None:
                regions.append(region)
                return None if complete else ()
        try:
            point, unique = locate(a, b, tol)
        except np.linalg.LinAlgError:
            point, unique = None, False
        if point is not None:
            record(point, a, b)
            if unique:
                return None
            if point.kind == "tangent":
                return ()
        return _split(a, b, depth, isolate=True)

    result = _search(
        first,
        second,
        tolerance,
        max_depth,
        max_pairs,
        first_charts,
        second_charts,
        inspect,
        isolate=True,
        second_order=True,
        diagonal=diagonal if copies else None,
    )
    return SingularReport(tuple(points), tuple(regions), *result)
