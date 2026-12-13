"""Batched nearest triangle search with conservative bounds and exact finalists."""

import numpy as np

from ._projection import project

_GUARD = 256 * np.finfo(float).eps
_FLOOR = 64 * np.finfo(float).tiny


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _length(v):
    """Use the scaled norm path only for extreme coordinate magnitudes."""
    norm2 = _dot(v, v)
    rare = (norm2 < np.finfo(float).tiny) | ~np.isfinite(norm2)
    length = np.sqrt(norm2)
    if rare.any():
        length[rare] = np.hypot.reduce(v[rare], axis=1)
    return length


def _witness(v):
    """Choose a point in the triangle near the origin. Inputs are scaled.

    These weights need only be convex. Roundoff or a poorly conditioned
    triangle can weaken pruning but never decides the final feature.
    """
    a, b, c = v.transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    weights = np.column_stack([_dot(normal, np.cross(x, y)) for x, y in ((b, c), (c, a), (a, b))])
    total = weights.sum(axis=1)
    interior = (total > 0) & (weights >= 0).all(axis=1)
    point = np.empty_like(a)
    point[interior] = np.einsum(
        "ij,ijk->ik", weights[interior] / total[interior, None], v[interior]
    )

    # For an exterior projection use the best clamped segment projection.
    start = v[~interior]
    if len(start):
        end = start[:, [1, 2, 0]]
        edges = end - start
        length2 = _dot(edges, edges)
        t = np.clip(-_dot(start, edges) / np.where(length2 > 0, length2, 1.0), 0.0, 1.0)
        candidates = start + t[:, :, None] * edges
        best = _dot(candidates, candidates).argmin(axis=1)
        point[~interior] = candidates[np.arange(len(start)), best]
    return point


def _bounds(triangles, points):
    """Enclose the minimum distance using a witness and a supporting plane."""
    delta = triangles - points[:, None]
    scale = abs(delta).max(axis=(1, 2))
    v = delta / scale[:, None, None]
    point = _witness(v)
    length = np.sqrt(_dot(point, point))
    # Any unit direction works. The minimum projection of the vertices is
    # a lower bound on the projection of every point in their convex hull.
    direction = point / np.where(length > 0, length, 1.0)[:, None]
    lower = _dot(v, direction[:, None]).min(axis=1)
    low = (lower - _GUARD) * scale - _FLOOR
    high = (length + _GUARD) * scale + _FLOOR
    safe = np.isfinite(low) & np.isfinite(high) & (length > _FLOOR)
    return np.where(safe, low, 0.0), np.where(np.isfinite(high), high, np.inf)


def nearest(shell, tree, points):
    """Keep per-query upper bounds across traversal batches."""
    radii = np.full(len(points), np.inf)
    hits = [None] * len(points)

    def select(queries, nodes, level):
        p = points[queries]
        lo, hi = tree.levels[level]
        # The first leaf of each subtree supplies an actual surface vertex,
        # often much closer than the farthest corner of its bounding box.
        rows = tree.order[nodes << level]
        sample = shell.vertices[shell.triangles[rows, 0]]
        upper = _length(sample - p)
        lower = _length(np.maximum(np.maximum(lo[nodes] - p, p - hi[nodes]), 0.0))
        np.minimum.at(radii, queries, upper * (1 + _GUARD) + _FLOOR)
        return lower * (1 - _GUARD) - _FLOOR <= radii[queries]

    # An overflowed upper bound retains the pair for the integer comparison.
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        for queries, faces in tree.point_pairs(len(points), select):
            triangles = shell.vertices[shell.triangles[faces]]
            p = points[queries]
            low, high = _bounds(triangles, p)
            np.minimum.at(radii, queries, high)
            keep = np.flatnonzero(low <= radii[queries])
            for k in keep:
                q = queries[k]
                hit = project(triangles[k].tolist(), p[k].tolist(), int(faces[k]))
                if hit.precedes(hits[q]):
                    hits[q] = hit
    return hits


def source_bounds(shell, tree, points, distance, faces):
    """Enclose the unsigned distance using local correspondence bounds."""
    d = np.nextafter(abs(distance), 0)
    errors = shell.error_bounds
    low = d - errors[faces]
    high = np.nextafter(abs(distance), np.inf) + errors[faces]

    def select(queries, nodes, level):
        left, right = tree.levels[level]
        p = points[queries]
        box = _length(np.maximum(np.maximum(left[nodes] - p, p - right[nodes]), 0))
        lower = np.maximum(d[queries], box * (1 - _GUARD) - _FLOOR)
        return lower - tree.errors[level][nodes] < low[queries]

    # Every source facet contributes a lower bound. A subtree can be
    # discarded only if even its largest displacement cannot lower the
    # current minimum. Any retained facet also supplies an upper witness.
    for q, rows in tree.point_pairs(len(points), select):
        a, b = _bounds(shell.vertices[shell.triangles[rows]], points[q])
        np.minimum.at(low, q, np.maximum(d[q], a) - errors[rows])
        np.minimum.at(high, q, b + errors[rows])
    return np.column_stack((np.maximum(0, np.nextafter(low, -np.inf)), np.nextafter(high, np.inf)))
