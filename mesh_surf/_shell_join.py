"""Explicit vertex identifications along matching polygonal boundary chains."""

from itertools import pairwise

import numpy as np

from ._mesh import edge, valid_id
from ._shell_topology import _forest
from ._triangle_split import _key


def _free_edges(triangles):
    """Recompute free edges from incidence, including for user-created snapshots."""
    a = triangles.ravel()
    b = triangles[:, [1, 2, 0]].ravel()
    stride = int(a.max()) + 1
    keys = _key(a, b, stride)
    ids, counts = np.unique(keys, return_counts=True)
    return {divmod(int(key), stride) for key in ids[counts == 1]}


def _links(meshes, joins):
    free = {}

    def chain(source, indices):
        i = valid_id(source, len(meshes), "source")
        if i not in free:
            free[i] = _free_edges(np.asarray(meshes[i].triangles, dtype=np.intp))
        path = [valid_id(j, len(meshes[i].vertices), "vertex") for j in indices]
        if len(path) < 2 or any(edge(a, b) not in free[i] for a, b in pairwise(path)):
            raise ValueError(f"expected a chain of free edges on source {i}")
        return i, path

    for first, second in joins:
        a, x = chain(*first)
        b, y = chain(*second)
        if len(x) != len(y):
            raise ValueError("boundary chains need the same number of vertices")
        yield a, x, b, y


def _diameter(vertices, roots, members):
    """Check all members of a transitive join, including indirect partners."""
    order = members[np.argsort(roots[members])]
    starts = np.r_[0, np.flatnonzero(np.diff(roots[order])) + 1]
    counts = np.diff(np.r_[starts, len(order)])
    worst = 0.0
    for n in np.unique(counts):
        if n < 2:
            continue
        blocks = order[starts[counts == n, None] + np.arange(n)]
        points = vertices[blocks]
        for i in range(n - 1):
            with np.errstate(over="ignore"):
                delta = points[:, i + 1 :] - points[:, i, None]
            worst = max(worst, float(np.hypot.reduce(delta, axis=2).max()))
    return worst


def join_chains(meshes, vertices, faces, maps, joins, tolerance):
    """Collapse only declared matching samples, keeping the lowest ID at a join."""
    links = [(maps[i][x], maps[j][y]) for i, x, j, y in _links(meshes, joins)]
    if not links:
        return vertices, faces, maps, 0.0
    left, right = (np.concatenate(parts) for parts in zip(*links, strict=True))
    roots, _ = _forest(len(vertices), left, right)
    gap = _diameter(vertices, roots, np.unique(np.concatenate((left, right))))
    if gap > tolerance:
        raise ValueError(f"join gap {gap:.8g} exceeds tolerance {tolerance:.8g}")
    keep, remap = np.unique(roots, return_inverse=True)
    joined = remap[faces]
    if np.any(joined == joined[:, [1, 2, 0]]):
        raise ValueError("join collapses a triangle")
    return vertices[keep], joined, [remap[m] for m in maps], gap
