"""Analytic local response to control perturbations at fixed parameters."""

import numpy as np

from ._patch import unit_normal


def normal_jacobian(surface, *site, side="++"):
    """Map control IDs to 3 by 3 matrices d(unit normal)/d(control position).

    Matrices multiply XYZ column increments. A limiting normal alone is
    insufficient because this differential needs a regular tangent frame.
    """
    rows = surface.basis_derivatives(*site, side=side)
    _, a, b, _ = surface.frame(*site, side=side)
    n = unit_normal(a, b)
    x, y = abs(a).max(), abs(b).max()
    u, v = a / x, b / y
    det = np.hypot.reduce(np.cross(u, v))
    dual_u = np.cross(v, n) / det / x
    dual_v = np.cross(n, u) / det / y
    return {i: -np.outer(r.du * dual_u + r.dv * dual_v, n) for i, r in rows.items()}
