"""Topological triangle splits shared by feature insertion and error refinement."""

import numpy as np

from ._triangulate import TriangulationError


class TriangleLimit(ValueError):
    """The initial polygons alone exceed the triangle budget."""


def _key(a, b, stride):
    return np.minimum(a, b).astype(np.int64) * stride + np.maximum(a, b)


def _edges(triangles):
    a, b = triangles.ravel(), triangles[:, [1, 2, 0]].ravel()
    key = _key(a, b, int(a.max()) + 1)
    _, first, edges, counts = np.unique(
        key, return_index=True, return_inverse=True, return_counts=True
    )
    forward = np.bincount(edges, weights=a < b)
    if (counts > 2).any() or (a == b).any() or np.any(forward[counts == 2] != 1):
        raise TriangulationError("nonmanifold trim triangulation")
    boundary = first[counts == 1]
    return edges.reshape(-1, 3), first, boundary


def _pairs(triangles, positions):
    rows, k = divmod(positions, 3)
    return np.column_stack((triangles[rows, k], triangles[rows, (k + 1) % 3]))


def _fan(state, rows, centers, size):
    """Insert interior samples when all three boundary edges are protected."""
    triangles, uv, charts, regions = state
    ids = np.arange(size, size + len(rows))
    keep = np.ones(len(triangles), dtype=bool)
    keep[rows] = False
    tris, sites = [triangles[keep]], [uv[keep]]
    for i in range(3):
        k = [i, (i + 1) % 3]
        tris.append(np.column_stack((triangles[rows][:, k], ids)))
        sites.append(np.concatenate((uv[rows][:, k], centers[:, None]), axis=1))
    return (
        np.concatenate(tris),
        np.concatenate(sites),
        np.concatenate([charts[keep], *([charts[rows]] * 3)]),
        np.concatenate([regions[keep], *([regions[rows]] * 3)]),
    )


def _templates():
    # Local sites 0,1,2 are the corners. 3,4,5 bisect AB, BC and CA.
    # A marked edge is split on *both* incident triangles in the same pass.
    # _enclose reuses the unchanged prefix, so keep pattern zero first.
    patterns = {0: [[0, 1, 2]], 7: [[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]]}
    for i in range(3):
        a, b, c = i, (i + 1) % 3, (i + 2) % 3
        p, q = a + 3, b + 3
        patterns[1 << a] = [[a, p, c], [p, b, c]]
        mask = (1 << a) | (1 << b)
        patterns[mask] = [[p, b, q], [a, p, q], [a, q, c]]
        patterns[mask + 8] = [[p, b, q], [a, p, c], [p, q, c]]
    return patterns


_TEMPLATES = _templates()


def _split(state, mid, mid_ids, marked, xyz):
    triangles, uv, charts, regions = state
    ids = np.concatenate((triangles, mid_ids), axis=1)
    sites = np.concatenate((uv, mid), axis=1)
    patterns = marked @ [1, 2, 4]
    # With two marked edges, bisect the longer one to the opposite vertex.
    # This chooses the shorter of the two diagonals of the remaining quad.
    lengths = np.hypot.reduce(xyz - xyz[:, [1, 2, 0]], axis=2)
    for i, mask in enumerate((3, 6, 5)):
        patterns[(patterns == mask) & (lengths[:, i] > lengths[:, (i + 1) % 3])] += 8
    blocks = []
    for mask, template in _TEMPLATES.items():
        rows = np.flatnonzero(patterns == mask)
        if rows.size:
            corners = np.ravel(template)
            blocks.append(
                (
                    ids[rows][:, corners].reshape(-1, 3),
                    sites[rows][:, corners].reshape(-1, 3, 2),
                    np.repeat(charts[rows], len(template)),
                    np.repeat(regions[rows], len(template)),
                )
            )
    return tuple(np.concatenate(parts) for parts in zip(*blocks))
