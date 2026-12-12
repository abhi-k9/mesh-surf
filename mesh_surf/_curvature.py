"""Signed principal curvatures at regular surface samples."""

import numpy as np

from ._patch import unit_normal


def principal_curvatures(jet):
    """Return ascending eigenvalues of the second form in an orthonormal frame.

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
    sine = dot(np.cross(normal, u), v)
    l_uu = dot(normal, jet.duu) / su / su
    l_uv = dot(normal, jet.duv) / su / sv
    l_vv = dot(normal, jet.dvv) / sv / sv
    mixed = (l_uv - cosine * l_uu) / sine
    last = (l_vv - cosine * (2 * l_uv - cosine * l_uu)) / sine / sine
    hessian = np.empty(su.shape + (2, 2))
    hessian[..., 0, 0] = l_uu
    hessian[..., 1, 0] = hessian[..., 0, 1] = mixed
    hessian[..., 1, 1] = last
    return np.linalg.eigvalsh(hessian)
