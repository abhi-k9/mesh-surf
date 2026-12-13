"""Numerical normal enclosures from restricted rational derivative nets."""

import numpy as np

from ._bounds import Bounds
from ._cell_bounds import _PAD, overlaps
from ._patch import normal_field


def _cross_box(du, dv):
    # Positive rescalings leave the direction unchanged.
    u = du / du.max_abs().max(axis=1, keepdims=True)
    v = dv / dv.max_abs().max(axis=1, keepdims=True)
    i, j = [1, 2, 0], [2, 0, 1]
    cross = u[:, i] * v[:, j] - u[:, j] * v[:, i]
    return Bounds(cross.lo - _PAD, cross.hi + _PAD)


def _cone(box, face):
    # A positive axial projection and bounded transverse length give a
    # cone around the facet. Fail closed if regularity is inconclusive.
    forward = (box * face).sum().lo
    i, j = [1, 2, 0], [2, 0, 1]
    transverse = box[:, i] * face[:, j] - box[:, j] * face[:, i]
    radius = np.hypot.reduce(transverse.max_abs(), axis=1)
    angle = np.arctan2(radius, forward) + _PAD
    regular = np.any(box.min_abs() > 0, axis=1)
    return np.where(regular, np.where(forward > 0, angle, np.pi), np.inf)


def _enclose(cells, uv, face):
    result = np.full(len(uv), -np.inf)
    for rows, _, _, fields in overlaps(cells, uv.min(axis=1), uv.max(axis=1)):
        box = _cross_box(fields[1], fields[2])
        np.maximum.at(result, rows, _cone(box, face[rows]))
    result[~np.isfinite(result)] = np.inf
    return result


def normal_bounds(cells, groups, uv, xyz, sampled):
    """Bound all incident cells, retaining the measured maximum as a floor."""
    result = sampled.copy()
    with np.errstate(all="ignore"):
        for chart, rows in groups:
            for start in range(0, len(rows), 512):
                ids = rows[start : start + 512]
                a, b, c = xyz[ids].transpose(1, 0, 2)
                face, valid = normal_field(b - a, c - a)
                angles = _enclose(cells[chart], uv[ids], face)
                angles[~valid] = np.inf
                result[ids] = np.maximum(angles, result[ids])
    result.setflags(write=False)
    return result
