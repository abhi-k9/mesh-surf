"""Numerical normal enclosures from restricted rational derivative nets."""

import numpy as np

from ._bounds import Bounds
from ._cell_bounds import _PAD, overlaps
from ._fan import CORNERS
from ._patch import normal_field


def singular_corners(surface, chart, sites):
    """Flag boxes or triangles containing a known zero-rank chart corner."""
    mask = np.zeros(len(sites), dtype=bool)
    if chart is not None and chart != -1:
        for k, corner in enumerate(CORNERS):
            if (chart, k) in surface._singular:
                # A chart extreme must be attained in both coordinates.
                mask |= ((sites == corner).all(axis=2)).any(axis=1)
    return mask


def _cross_box(du, dv):
    # Positive rescalings leave the direction unchanged.
    # Direct division also works when the reciprocal scale would overflow.
    def normalized(field):
        scale = field.max_abs().max(axis=1, keepdims=True)
        return Bounds(field.lo / scale, field.hi / scale)

    u, v = normalized(du), normalized(dv)
    i, j = [1, 2, 0], [2, 0, 1]
    cross = u[:, i] * v[:, j] - u[:, j] * v[:, i]
    return Bounds(cross.lo - _PAD, cross.hi + _PAD)


_CORNERS = np.indices((2, 2, 2)).reshape(3, -1).T.astype(bool)


def _cone(box, face):
    """A forward circular cone is convex, so testing its eight generators suffices."""
    corners = np.where(_CORNERS, box.hi[:, None], box.lo[:, None])

    def maximum(vectors, axis):
        axial = np.sum(vectors * axis[:, None], axis=2)
        transverse = np.hypot.reduce(np.cross(vectors, axis[:, None]), axis=2)
        return np.arctan2(transverse, axial).max(axis=1) + _PAD

    angle = maximum(corners, face)
    valid = (
        np.isfinite(angle) & np.all(box.lo <= box.hi, axis=1) & np.any(box.min_abs() > 0, axis=1)
    )
    # A wide spherical cap need not be convex. Center a second cap
    # on the closest point of the box to zero. Its projection on every
    # box vector is at least its own squared length, hence positive.
    wide = np.flatnonzero(valid & (angle >= np.pi / 2))
    if len(wide):
        nearest = np.clip(0.0, box.lo[wide], box.hi[wide])
        axis = nearest / np.hypot.reduce(nearest, axis=1)[:, None]
        radius = maximum(corners[wide], axis)
        turn = maximum(axis[:, None], face[wide])
        angle[wide] = np.where(radius < np.pi / 2, np.minimum(np.pi, radius + turn), np.pi)
    return np.where(valid, angle, np.inf)


def _box_angles(cells, uv, face, frames=None):
    result = np.full(len(uv), -np.inf)
    for rows, _, _, fields in overlaps(
        cells, uv.min(axis=1), uv.max(axis=1), first_only=True, frames=frames
    ):
        box = _cross_box(fields[1], fields[2])
        np.maximum.at(result, rows, _cone(box, face[rows]))
    result[~np.isfinite(result)] = np.inf
    return result


def _enclose(cells, uv, face, target=0.0):
    result = _box_angles(cells, uv, face)
    # A narrow tilted plane can lose all correlation in world-coordinate
    # intervals. Rotate the homogeneous fields before taking their hulls.
    rows = np.flatnonzero((result > target) & np.isfinite(face).all(axis=1))
    if len(rows):
        z = face[rows]
        hint = np.eye(3)[abs(z).argmin(axis=1)]
        x = np.cross(hint, z)
        x /= np.hypot.reduce(x, axis=1)[:, None]
        frames = np.stack((x, np.cross(z, x), z), axis=2)
        axis = np.broadcast_to([0.0, 0.0, 1.0], z.shape)
        local = _box_angles(cells, uv[rows], axis, frames)
        result[rows] = np.minimum(result[rows], local)
    return result


def _tighten(cells, uv, face, upper, sampled, target):
    """Recheck four virtual children against the same stored facet."""
    rows = np.flatnonzero((upper > target) & (sampled <= target))
    if not len(rows):
        return
    tri = uv[rows]
    a, b = 0.5 * tri, 0.5 * tri[:, [1, 2, 0]]
    mid = a + b
    # Restrict only when each midpoint is exactly representable. A
    # rounded interior edge could otherwise leave an unchecked sliver.
    # TwoSum recovers the addition residual including across zero.
    z = mid - a
    exact = (((a - (mid - z)) + (b - z) == 0) & (a * 2 == tri)).all(axis=(1, 2))
    rows = rows[exact]
    if not len(rows):
        return
    sites = np.concatenate((tri[exact], mid[exact]), axis=1)
    pattern = [[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]]
    children = sites[:, pattern].reshape(-1, 3, 2)
    refined = _enclose(cells, children, np.repeat(face[rows], 4, axis=0), target)
    upper[rows] = np.minimum(upper[rows], refined.reshape(-1, 4).max(axis=1))


def normal_bounds(cells, groups, uv, xyz, sampled, target, *, pole_surface=None):
    """Bound all incident cells, retaining the measured maximum as a floor."""
    result = sampled.copy()
    with np.errstate(all="ignore"):
        for chart, rows in groups:
            parents = {}
            for start in range(0, len(rows), 512):
                ids = rows[start : start + 512]
                a, b, c = xyz[ids].transpose(1, 0, 2)
                face, valid = normal_field(b - a, c - a)
                angles = _enclose(cells[chart], uv[ids], face, target)
                _tighten(cells[chart], uv[ids], face, angles, sampled[ids], target)
                if pole_surface is not None:
                    pole_angles(
                        pole_surface,
                        chart,
                        cells[chart],
                        uv[ids],
                        face,
                        angles,
                        target,
                        parents=parents,
                    )
                angles[~valid] = np.inf
                result[ids] = np.maximum(angles, result[ids])
    result.setflags(write=False)
    return result


def pole_angles(surface, chart, cells, boxes, axes, angles, target=0.0, *, parents=None):
    """Check each polynomial piece of a box that touches a known cubic pole."""
    from ._lr import Cell
    from ._mesh_bounds import _subnet, pole_subnet
    from ._pole import corner_polynomial, polynomial, profile_cells
    from ._pole_normals import hull_angle, normal_hull

    if chart is None or chart == -1 or not surface._singular:
        return
    # Cache the active profile breakpoints and one net per polynomial
    # span across chart batches. Restricted children are batch-local.
    if parents is None:
        parents = {}
    cache = {}

    def hull(k, index, nets, ctx, root, span, region):
        parent = k, index, span
        if parent not in parents:
            i, j = CORNERS[k]
            h = None
            if (chart, k) in surface._singular:
                h = corner_polynomial(surface._net((chart, k))[0, 0], span, (i, j), ctx.details)
            if h is None:
                h = polynomial(pole_subnet(nets[0, 0][index], root, span), span, ctx.details)
            singular = (chart, k) in surface._singular and span[i] == i and span[2 + j] == j
            parents[parent] = None if h is None else normal_hull(h, (i, j) if singular else None)
        full = parents[parent]
        if full is None or span == region:
            return full
        # Restrict the normal polynomial, avoiding differences of nearby
        # positions. On an edge the live weight scales as the cube of
        # the gap. Retain the wider bound before it can underflow.
        width = min(
            (region.u1 - region.u0) / (span.u1 - span.u0),
            (region.v1 - region.v0) / (span.v1 - span.v0),
        )
        if width < 1e-90:
            return full
        key = parent, region
        if key not in cache:
            cache[key] = _subnet(full, span, region)
        return cache[key]

    for row, box in enumerate(boxes):
        (u, v), (x, y) = box.min(axis=0), box.max(axis=0)
        pole = any(
            (chart, k) in surface._singular and (u, x)[i] == i and (v, y)[j] == j
            for k, (i, j) in enumerate(CORNERS)
        )
        if not pole and angles[row] <= target:
            continue
        worst = 0.0
        for k, (roots, nets, ctx) in enumerate(cells):
            for index, root in enumerate(roots):
                root = Cell(*root)
                if root.u1 <= u or root.u0 >= x or root.v1 <= v or root.v0 >= y:
                    continue
                key = k, index
                if key not in parents:
                    parents[key] = profile_cells(root, ctx.details)
                for span in parents[key]:
                    a, b, c, d = span
                    region = Cell(max(a, u), min(b, x), max(c, v), min(d, y))
                    if region.u0 >= region.u1 or region.v0 >= region.v1:
                        continue
                    net = hull(k, index, nets, ctx, root, span, region)
                    worst = max(worst, hull_angle(net, axes[row]))
        angles[row] = worst if pole else min(worst, angles[row])
