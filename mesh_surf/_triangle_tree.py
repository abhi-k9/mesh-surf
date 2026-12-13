"""Packed hierarchy of closed triangle boxes with bounded traversal batches."""

import numpy as np

_BATCH = 8192


def _spread(x):
    """Leave two zero bits between each pair of the low ten bits."""
    x = (x | (x << 16)) & 0x030000FF
    x = (x | (x << 8)) & 0x0300F00F
    x = (x | (x << 4)) & 0x030C30C3
    return (x | (x << 2)) & 0x09249249


def _order(lo, hi):
    """Morton order of box centers. Quantization only affects traversal order."""
    center = lo * 0.5 + hi * 0.5
    scale = abs(center).max(axis=0)
    center /= np.where(scale == 0, 1.0, scale)
    center -= center.min(axis=0)
    span = center.max(axis=0)
    center /= np.where(span == 0, 1.0, span)
    x, y, z = _spread((center * 1023).astype(np.uint32)).T
    return np.argsort(x | (y << 1) | (z << 2), kind="stable")


class TriangleTree:
    """Level zero holds one unrounded bounding box per original triangle."""

    def __init__(self, shell):
        xyz = shell.vertices[shell.triangles]
        lo, hi = xyz.min(axis=1), xyz.max(axis=1)
        self.order = _order(lo, hi)
        lo, hi = lo[self.order], hi[self.order]
        self.levels = [(lo, hi)]
        self.errors = [] if shell.error_bounds is None else [shell.error_bounds[self.order]]
        while len(lo) > 1:
            starts = np.arange(0, len(lo), 2)
            lo = np.minimum.reduceat(lo, starts, axis=0)
            hi = np.maximum.reduceat(hi, starts, axis=0)
            self.levels.append((lo, hi))
            if self.errors:
                self.errors.append(np.maximum.reduceat(self.errors[-1], starts))

    def point_pairs(self, count, select):
        """Visit point/box pairs in bounded batches, yielding surviving leaves."""

        def visit(level, queries, nodes):
            keep = select(queries, nodes, level)
            queries, nodes = queries[keep], nodes[keep]
            if level == 0:
                if len(queries):
                    yield queries, self.order[nodes]
                return
            size = len(self.levels[level - 1][0])
            for start in range(0, len(nodes), _BATCH):
                part = slice(start, start + _BATCH)
                children, valid = _children(nodes[part], size)
                yield from visit(level - 1, np.repeat(queries[part], 2)[valid], children[valid])

        for start in range(0, count, _BATCH):
            queries = np.arange(start, min(count, start + _BATCH))
            yield from visit(len(self.levels) - 1, queries, np.zeros_like(queries))

    def rays(self, points):
        """Candidates for +Z rays shifted infinitesimally in +X and +Y."""

        def select(queries, nodes, level):
            lo, hi = self.levels[level]
            lo, hi = lo[nodes], hi[nodes]
            p = points[queries]
            keep = ((lo[:, :2] <= p[:, :2]) & (p[:, :2] < hi[:, :2])).all(axis=1)
            return keep & (hi[:, 2] >= p[:, 2])

        return self.point_pairs(len(points), select)

    def upward(self, point):
        rows = [faces for _, faces in self.rays(point[None])]
        return np.concatenate(rows) if rows else np.empty(0, dtype=np.intp)


def _children(rows, size):
    children = 2 * np.repeat(rows, 2)
    children[1::2] += 1
    return children, children < size


def candidates(first, second):
    """Yield each intersecting box pair once, in deterministic spatial order."""
    same = first is second

    def visit(i, j, a, b):
        lo, hi = first.levels[i]
        low, high = second.levels[j]
        keep = np.all(lo[a] <= high[b], axis=1) & np.all(low[b] <= hi[a], axis=1)
        a, b = a[keep], b[keep]
        if i == j == 0:
            if len(a):
                x, y = first.order[a], second.order[b]
                if same:
                    x, y = np.minimum(x, y), np.maximum(x, y)
                yield x, y
            return

        # Expand the deeper side or both at equal depth. Limit the frontier
        # even if every box overlaps every other box.
        for start in range(0, len(a), _BATCH):
            x, y = a[start : start + _BATCH], b[start : start + _BATCH]
            if i >= j:
                x, valid = _children(x, len(first.levels[i - 1][0]))
                x, y = x[valid], np.repeat(y, 2)[valid]
            if j >= i:
                y, valid = _children(y, len(second.levels[j - 1][0]))
                x, y = np.repeat(x, 2)[valid], y[valid]
            if same:
                # Only diagonal parents can contain within-node pairs.
                upper = x < y if i == 1 else x <= y
                x, y = x[upper], y[upper]
            yield from visit(i - (i >= j), j - (j >= i), x, y)

    if not same or len(first.order) > 1:
        root = np.zeros(1, dtype=np.intp)
        yield from visit(len(first.levels) - 1, len(second.levels) - 1, root, root)
