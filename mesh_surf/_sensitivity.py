"""Analytic local response to control perturbations at fixed parameters."""

import numpy as np

from ._bezier import Derivatives
from ._patch import unit_normal
from ._trim import TrimmedSurface
from .panel import SplinePanel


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


def weight_derivatives(surface, *site, side="++"):
    """Position and partial responses to each control's log weight.

    The input variable is log(w_i), keeping all Euclidean positions fixed.
    """
    rows = surface.basis_derivatives(*site, side=side)
    source = surface.surface if isinstance(surface, TrimmedSurface) else surface
    p, u, v, uu, uv, vv = source._evaluate(*site, side, 2, local=True)
    result = {}
    for i, r in rows.items():
        key = source._key(i) if isinstance(source, SplinePanel) else i
        h = source._values[key]
        d = h[:3] / h[3] - p
        result[i] = Derivatives(
            r.value * d,
            r.du * d - r.value * u,
            r.dv * d - r.value * v,
            r.duu * d - 2 * r.du * u - r.value * uu,
            r.duv * d - r.dv * u - r.du * v - r.value * uv,
            r.dvv * d - 2 * r.dv * v - r.value * vv,
        )
    return result
