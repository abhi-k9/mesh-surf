"""Curvature operators and signed principal curvatures at regular surface samples."""

import numpy as np

from ._patch import unit_normal


def _frame_and_form(jet):
    """Express the second fundamental form in an orthonormal tangent frame.

    Scale both tangents separately, then triangularly change basis to avoid
    subtracting nearly equal terms in the first fundamental determinant.
    """
    normal = unit_normal(jet.du, jet.dv)
    su = np.hypot.reduce(jet.du, axis=-1)
    sv = np.hypot.reduce(jet.dv, axis=-1)
    u, v = jet.du / su[..., None], jet.dv / sv[..., None]

    def dot(a, b):
        return np.sum(a * b, axis=-1)

    cosine = dot(u, v)
    transverse = np.cross(normal, u)
    sine = dot(transverse, v)
    l_uu = dot(normal, jet.duu) / su / su
    l_uv = dot(normal, jet.duv) / su / sv
    l_vv = dot(normal, jet.dvv) / sv / sv
    mixed = (l_uv - cosine * l_uu) / sine
    last = (l_vv - cosine * (2 * l_uv - cosine * l_uu)) / sine / sine
    hessian = np.empty(su.shape + (2, 2))
    hessian[..., 0, 0] = l_uu
    hessian[..., 1, 0] = hessian[..., 0, 1] = mixed
    hessian[..., 1, 1] = last
    return u, transverse, hessian


def principal_curvatures(jet):
    """Return the signed curvatures in ascending order."""
    return np.linalg.eigvalsh(_frame_and_form(jet)[2])


def shape_operator(jet):
    """Extend the tangent shape operator by zero in the normal direction."""
    u, v, form = _frame_and_form(jet)
    frame = np.stack((u, v), axis=-1)
    return frame @ form @ frame.swapaxes(-1, -2)
