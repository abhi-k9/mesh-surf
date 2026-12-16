"""Exclude ordinary seams using sufficient tests for local injectivity."""

import numpy as np

from ._fan import CORNERS
from ._spatial import _EPS


def _separated(rays):
    """All positive combinations of the derivative boxes avoid zero.

    Use the sum of their central directions as a candidate separating
    vector. The lower support of every entire box must be positive.
    """
    lo = np.vstack([r.lo for r in rays])
    hi = np.vstack([r.hi for r in rays])
    center = lo + hi
    lengths = np.sqrt(np.sum(center**2, axis=1))
    if np.any(lengths == 0):
        return False
    unit = center / lengths[:, None]
    total = unit.sum(axis=0)
    if np.all(np.minimum(lo * total, hi * total).sum(axis=1) > _EPS):
        return True
    # A skew fan may have most rays near one side of the halfspace.
    # Try bisecting the two most divergent central directions.
    if len(unit) > 32:
        i = np.argmin(unit @ total)
        j = np.argmin(unit @ unit[i])
    else:
        i, j = divmod(np.argmin(unit @ unit.T), len(unit))
    direction = unit[i] + unit[j]
    if np.all(np.minimum(lo * direction, hi * direction).sum(axis=1) > _EPS):
        return True
    if len(lo) == len(rays) or np.any(((lo <= 0) & (hi >= 0)).all(axis=1)):
        return False
    # For moving fans try a few minimum-norm convex hull iterations.
    # Each support query includes the complete boxes, not just their centers.
    x = center.mean(axis=0) * 0.5
    for _ in range(12):
        corners = np.where(x >= 0, lo, hi)
        dots = corners @ x
        k = np.argmin(dots)
        if dots[k] > _EPS:
            return True
        step = corners[k] - x
        length = step @ step
        if length <= _EPS**2:
            break
        x = x + step * np.clip(-(step @ x) / length, 0.0, 1.0)
    return False


def _injective(u, v):
    # A monotone path between the two sites has displacements of the
    # same or opposite signs. Both cases must exclude a zero chord.
    return _separated((*u, *v)) and _separated((*u, *(-r for r in v)))


def _edge(part, k):
    """Tangent along the wound edge, inward tangent and edge interval."""
    a, b, c, d = part.cell
    if k == 0 and c == 0:
        return part.du, part.dv, a, b
    if k == 1 and b == 1:
        return part.dv, -part.du, c, d
    if k == 2 and d == 1:
        return -part.du, -part.dv, 1 - b, 1 - a
    if k == 3 and a == 0:
        return -part.dv, part.du, 1 - d, 1 - c
    return None


def _corner(part, k):
    u, v = CORNERS[k]
    if u in part.cell[:2] and v in part.cell[2:]:
        return (-part.du if u else part.du, -part.dv if v else part.dv)
    return None


def _join(a, b, topology_only):
    """True for a proven trivial join, False for an uncertain join, None if disjoint.

    Called only for two pieces of the same surface. A common UV point
    is never an intersection witness, even if the tangents collapse.
    In topology_only mode return False for every intrinsic join.
    """
    if a is b:
        return False if topology_only else _injective((a.du,), (a.dv,))
    if a.source.chart == b.source.chart:
        x, y = a.cell, b.cell
        if x.u1 < y.u0 or y.u1 < x.u0 or x.v1 < y.v0 or y.v1 < x.v0:
            return None
        return False if topology_only else _injective((a.du, b.du), (a.dv, b.dv))

    faces = a.source.surface._topology.faces
    f, g = faces[a.source.chart], faces[b.source.chart]
    common = None
    for i, vertex in enumerate(f):
        if vertex not in g:
            continue
        j = g.index(vertex)
        if f[(i + 1) % 4] == g[j - 1]:
            # Reverse the second edge to compare increasing trace
            # parameters, and unfold the two inward axes across the join.
            left, right = _edge(a, i), _edge(b, (j - 1) % 4)
            if left and right:
                du, dv, s, t = left
                dx, dy, r, q = right
                if s <= 1 - r and 1 - q <= t:
                    return False if topology_only else _injective((du, -dx), (dv, -dy))
        ra, rb = _corner(a, i), _corner(b, j)
        if ra and rb:
            if topology_only:
                return False
            common = _separated((*ra, -rb[0], -rb[1]))
    return common


def shared_boundary(a, b, *, topology_only=False):
    """Retry uncertain joins with the full directional coefficient set."""
    result = _join(a, b, topology_only)
    if result is False and not topology_only and hasattr(type(a), "chord_cone"):
        return _join(a.chord_cone, b.chord_cone, False) or radial_join(a, b) or trace_join(a, b)
    return result


def radial_join(a, b):
    """Disjoint sectors with only one common chart vertex."""
    from ._pole import radial

    if a.source.chart == b.source.chart:
        return False
    faces = a.source.surface._topology.faces
    f, g = faces[a.source.chart], faces[b.source.chart]
    shared = set(f).intersection(g)
    if len(shared) != 1:
        return False
    vertex = shared.pop()
    rays = []
    for part, face, sign in ((a, f, 1), (b, g, -1)):
        u, v = CORNERS[face.index(vertex)]
        if u not in part.cell[:2] or v not in part.cell[2:]:
            return False
        for p in (part.start, part.end) if hasattr(part, "start") else (part,):
            if p.polynomial is None:
                return False
            cone = radial(p.polynomial, u, v)
            if cone is None:
                return False
            rays.append(cone if sign == 1 else -cone)
    return _separated(rays)


def _trace(part, k):
    from ._bounds import Bounds
    from ._pole import generators

    rays = []
    for p in (part.start, part.end) if hasattr(part, "start") else (part,):
        if not p.direction_parts:
            return None
        # Wound edges 0..3 lie on v=0, u=1, v=1 and u=0 respectively.
        boundary = (2, 1, 3, 0)[k]
        for cell, net in p.direction_parts:
            if cell[boundary] != part.cell[boundary]:
                continue
            edge = np.rot90(net, -k)[:, :1]
            r = generators(edge, 0)
            if r is None:
                return None
            rays.append(r)
    if not rays:
        return None
    return Bounds(*(np.vstack(fields) for fields in zip(*rays)))


def trace_join(a, b):
    """Walk to the shared trace first, then along it and back out."""
    if a.source.chart == b.source.chart:
        return False
    faces = a.source.surface._topology.faces
    f, g = faces[a.source.chart], faces[b.source.chart]
    for i, v in enumerate(f):
        if v not in g:
            continue
        j = (g.index(v) - 1) % 4
        if f[(i + 1) % 4] != g[j]:
            continue
        x, y = _edge(a.chord_cone, i), _edge(b.chord_cone, j)
        if not x or not y or x[2] > 1 - y[2] or 1 - y[3] > x[3]:
            continue
        c, d = _trace(a, i), _trace(b, j)
        if c is not None and d is not None and _injective((c, -d), (x[1], -y[1])):
            return True
    return False
