"""Analytic local response to control perturbations at fixed parameters."""

import numpy as np

from ._basis_jet import tangent_components
from ._bezier import Derivatives
from ._patch import unit_normal
from ._trim import TrimmedSurface
from .panel import SplinePanel


def normal_jacobian(surface, *site, side="++", allow_poles=False):
    """Map control IDs to 3 by 3 matrices d(unit normal)/d(control position).

    Matrices multiply XYZ column increments. Set allow_poles to
    differentiate the oriented spoke normal at a cubic pole.
    """
    if not isinstance(allow_poles, (bool, np.bool_)):
        raise TypeError("allow_poles must be boolean")
    rows = surface.basis_derivatives(*site, side=side)
    source = surface.surface if isinstance(surface, TrimmedSurface) else surface
    if allow_poles:
        _, a, b, _, _ = surface.tangent_frame(*site, side=side)
    else:
        _, a, b, _ = surface.frame(*site, side=side)
    n = unit_normal(a, b)
    (fa, sa), (fb, sb) = tangent_components(source, site)
    x, y = abs(a).max(), abs(b).max()
    u, v = a / x, b / y
    det = np.hypot.reduce(np.cross(u, v))
    dual_u = np.cross(v, n) / det / x
    dual_v = np.cross(n, u) / det / y
    return {
        i: -np.outer(sa * getattr(r, fa) * dual_u + sb * getattr(r, fb) * dual_v, n)
        for i, r in rows.items()
    }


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
