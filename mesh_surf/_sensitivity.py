"""Analytic local response to control perturbations at fixed parameters."""

import numpy as np

from ._basis_jet import mesh_jet, tangent_components
from ._bezier import Derivatives
from ._patch import unit_normal
from ._pole_frames import SMALL_RADIUS
from ._trim import TrimmedSurface
from .panel import SplinePanel


def normal_jacobian(surface, *site, side="++", allow_poles=False):
    """Map control IDs to 3 by 3 matrices d(unit normal)/d(control position).

    Matrices multiply XYZ column increments. Set allow_poles to
    differentiate the oriented spoke normal at a cubic pole.
    """
    return _normal_response(surface, site, side, allow_poles, weights=False)


def normal_weight_derivatives(surface, *site, side="++", allow_poles=False):
    """Return the change of the unit normal per unit log weight at fixed XYZ."""
    return _normal_response(surface, site, side, allow_poles, weights=True)


@np.errstate(under="ignore")
def _normal_response(surface, site, side, allow_poles, *, weights):
    if not isinstance(allow_poles, (bool, np.bool_)):
        raise TypeError("allow_poles must be boolean")
    rows = surface.basis_derivatives(*site, side=side)
    source = surface.surface if isinstance(surface, TrimmedSurface) else surface
    (fa, sa), (fb, sb) = tangent_components(source, site)
    if (
        len(site) == 3
        and source._singular
        and fa == "du"
        and all(min(float(t), 1 - float(t)) < SMALL_RADIUS for t in site[1:])
    ):
        # Keep trim validation above. Native partials may have rounded
        # to zero, so scale both the control rows and geometry together.
        rows = mesh_jet(source, *site, side, scaled=True)
        p, a, b = source._evaluate(*site, side, 1, local=True, output="motion", allow_poles=False)
    elif allow_poles and fa == "duu":
        p, _, _, uu, _, vv = source._evaluate(*site, side, 2, local=True)
        a, b = sa * uu, sb * vv
    else:
        p, a, b = source._evaluate(*site, side, 1, local=True)
    n = unit_normal(a, b)
    x, y = abs(a).max(), abs(b).max()
    u, v = a / x, b / y
    det = np.hypot.reduce(np.cross(u, v))
    dual_u = np.cross(v, n) / det / x
    dual_v = np.cross(n, u) / det / y
    result = {}
    for i, r in rows.items():
        gradient = sa * getattr(r, fa) * dual_u + sb * getattr(r, fb) * dual_v
        if weights:
            # Terms along the frame vanish against n. Work in the local
            # origin to avoid subtracting large world positions.
            key = source._key(i) if isinstance(source, SplinePanel) else i
            h = source._values[key]
            result[i] = -gradient * ((h[:3] / h[3] - p) @ n)
        else:
            result[i] = -np.outer(gradient, n)
    return result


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
