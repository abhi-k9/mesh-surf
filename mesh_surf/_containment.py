"""Containment of disjoint closed oriented triangle components."""

from itertools import chain, groupby

import numpy as np

from ._dyadic import dot, lattice, normal, subtract


def _side(a, b, p):
    """Sign of orient2d(a, b, p + (t, t**2)) for infinitesimal positive t."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    value = dx * (p[1] - a[1]) - dy * (p[0] - a[0])
    # The coefficients in increasing powers are value, -dy and dx.
    return (value or -dy or dx) > 0


def _crossing(triangle, point):
    """Signed crossing of a vertical ray. The origin must be off the surface."""
    points, _ = lattice(chain(triangle, (point,)))
    tri, p = points[:3], points[3]
    n = normal(tri)
    if not n[2]:
        return 0
    positive = n[2] > 0
    for i in range(3):
        if _side(tri[i - 1], tri[i], p) != positive:
            return 0
    # The intersection height relative to p is height / n[2]. All tests
    # here are exact, including the sign for a gap of one representable step.
    height = dot(n, subtract(tri[0], p))
    if not height:
        return None
    if (height > 0) != positive:
        return 0
    return 1 if positive else -1


def _candidates(shell, tree, labels, lo, hi, rank, i):
    # A connected boundary disjoint from another lies wholly on one side.
    # A vertex is a safe probe even when the component has a hole.
    first = shell.components[i].faces[0]
    point = shell.vertices[shell.triangles[first, 0]]
    rows = tree.upward(point)
    owners = labels[rows]
    # Strict containment of all six extrema is necessary, never sufficient.
    mask = (lo[owners] < lo[i]).all(axis=1) & (hi[i] < hi[owners]).all(axis=1)
    rows = rows[mask]
    # Of all actual containers, the one with greatest minimum X lies inside
    # all the others. Try candidates in that order and stop at the first hit.
    order = np.argsort(-rank[labels[rows]], kind="stable")
    for owner, faces in groupby(rows[order], key=labels.__getitem__):
        winding = 0
        for row in faces:
            sign = _crossing(shell.vertices[shell.triangles[row]], point)
            if sign is None:
                yield int(owner), None
                return
            winding += sign
        yield int(owner), winding


def nesting(shell, tree, labels):
    """Return parents and depths in component order, or None for inconsistent rays."""
    size = len(shell.components)
    parents, depths = [None] * size, [0] * size
    if size == 1:
        return parents, depths
    lo, hi = np.empty((size, 3)), np.empty((size, 3))
    for i, component in enumerate(shell.components):
        xyz = shell.vertices[shell.triangles[component.faces]]
        lo[i], hi[i] = xyz.min(axis=(0, 1)), xyz.max(axis=(0, 1))

    # Strict enclosure implies strictly smaller minimum X. Parents are
    # therefore resolved before their children, without recursive descent.
    lower, upper = lo.min(axis=0), hi.max(axis=0)
    order = np.argsort(lo[:, 0], kind="stable")
    rank = np.empty(size, dtype=np.intp)
    rank[order] = np.arange(size)
    for i in order:
        if (lo[i] == lower).any() or (hi[i] == upper).any():
            continue
        for parent, winding in _candidates(shell, tree, labels, lo, hi, rank, i):
            if winding not in (0, 1):
                return None
            if winding == 1:
                parents[i] = parent
                depths[i] = depths[parent] + 1
                break
    return parents, depths
