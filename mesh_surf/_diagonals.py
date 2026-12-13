"""Improve poorly shaped triangles beside fixed trim boundaries."""

import numpy as np

from ._triangle_split import _edges, _key


def _quality(a, b, c):
    """Signed area over sum of squared sides in normalized parameters."""
    x, y = b - a, c - a
    scale = np.sum(x * x + y * y + (x - y) ** 2, axis=1)
    return (x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]) / np.where(scale > 0, scale, 1)


def center_fan(state, rim, features, limit):
    """Give a star-shaped disk its own interior vertex before face refinement."""
    tri, uv, charts, regions = state
    if (
        len(features)
        or len(tri) + 2 > limit
        or len(rim) != len(tri) + 2
        or (charts != charts[0]).any()
        or (regions != regions[0]).any()
    ):
        return state
    _, _, boundary = _edges(tri)
    if len(boundary) != len(rim):
        return state
    i, k = divmod(boundary, 3)
    j = (k + 1) % 3
    a, b = tri[i, k], tri[i, j]
    if len(np.unique(a)) != len(rim) or set(a) != rim.keys() or tri.max() + 1 != len(rim):
        return state
    # Use a translated mean and require strict visibility of every edge.
    p, q = uv[i, k], uv[i, j]
    center = p[0] + (p - p[0]).mean(axis=0)
    points = np.broadcast_to(center, p.shape)
    if not (_quality(p, q, points) > 1e-12).all():
        return state
    return (
        np.column_stack((a, b, np.full(len(a), len(a)))),
        np.stack((p, q, points), axis=1),
        charts[i],
        regions[i],
    )


def improve(state, spans, rim, features):
    """Flip independent interior diagonals, keeping seam and knot topology."""
    tri, uv, charts, regions = state
    stride = int(tri.max()) + 1
    protected = _key(*features.T, stride)
    fixed = np.zeros(stride, dtype=bool)
    fixed[list(rim)] = True
    changed = False
    # A bounded number of local sweeps. Quality is an aid to convergence,
    # never the acceptance criterion for either approximation tolerance.
    for _ in range(8):
        edges, first, _ = _edges(tri)
        last = first.copy()
        np.maximum.at(last, edges.ravel(), np.arange(tri.size))
        i, k = divmod(first, 3)
        j, l = divmod(last, 3)
        # ABC and BAD share AB. Consider CDB and DCA instead.
        a, b = tri[i, k], tri[i, (k + 1) % 3]
        c, d = tri[i, (k + 2) % 3], tri[j, (l + 2) % 3]
        allowed = (
            (i != j)
            & (charts[i] == charts[j])
            & (regions[i] == regions[j])
            & ~(fixed[c] & fixed[d])
        )
        if len(protected):
            allowed &= ~np.isin(_key(a, b, stride), protected)
        aa, bb = uv[i, k], uv[i, (k + 1) % 3]
        cc, dd = uv[i, (k + 2) % 3], uv[j, (l + 2) % 3]
        allowed &= (aa == uv[j, (l + 1) % 3]).all(axis=1) & (bb == uv[j, l]).all(axis=1)
        u = np.zeros_like(aa)
        v, w, x = ((p - aa) / spans for p in (bb, cc, dd))
        before = np.minimum(_quality(u, v, w), _quality(v, u, x))
        after = np.minimum(_quality(w, x, v), _quality(x, w, u))
        candidates = np.flatnonzero(allowed & (after > before + 1e-12) & (before > 0))
        if not len(candidates):
            break
        # A new edge must not duplicate an edge on another chart.
        proposed = _key(c[candidates], d[candidates], stride)
        unique, counts = np.unique(proposed, return_counts=True)
        occupied = np.concatenate((_key(a, b, stride), unique[counts > 1]))
        candidates = candidates[~np.isin(proposed, occupied)]
        if not len(candidates):
            break
        # Both incident triangles must select the same improving edge.
        order = candidates[np.argsort((after - before)[candidates], kind="stable")]
        best = np.full(len(tri), -1)
        rank = np.arange(len(order))
        np.maximum.at(best, i[order], rank)
        np.maximum.at(best, j[order], rank)
        take = order[(best[i[order]] == rank) & (best[j[order]] == rank)]
        for rows, ids, sites in ((i, (c, d, b), (cc, dd, bb)), (j, (d, c, a), (dd, cc, aa))):
            tri[rows[take]] = np.column_stack([values[take] for values in ids])
            uv[rows[take]] = np.stack([values[take] for values in sites], axis=1)
        changed = True
    return changed
