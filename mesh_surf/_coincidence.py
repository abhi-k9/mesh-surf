"""Positive-area overlap tests using paired parameter polygons and spline nets."""

from dataclasses import dataclass
from itertools import product
from math import comb

import numpy as np

from ._adjacency import _injective
from ._fan import CORNERS
from ._intersect import Contact, _delta, _eval, _site
from ._lr import Cell
from ._mesh_bounds import _subnet
from ._spatial import _EPS
from .panel import SplinePanel
from .spline_mesh import SplineMesh

_UNIT = Cell(0.0, 1.0, 0.0, 1.0)
_CORNERS = np.array(CORNERS, dtype=float)


@dataclass(frozen=True)
class CoincidentRegion:
    """Paired UV polygon vertices, ordered around the first parameter domain.

    The affine correspondence interpolates between these vertices in UV.
    Edges in model space may be curved. deviation_bound is in model units.
    """

    boundary: tuple[Contact, ...]
    deviation_bound: float


def _bounds(cell):
    return np.asarray(cell, dtype=float).reshape(2, 2).T


def _native(p, uv):
    lo, hi = _bounds(p.cell)
    return np.clip(np.where(uv == 1, hi, lo + uv * (hi - lo)), lo, hi)


def _region(a, b, left, right, error, tol):
    """Check positive local rank and evaluate both sides of the polygon."""

    def sites(p, coords):
        uvs = _native(p, coords)
        _, u, v = _eval(p, uvs.mean(axis=0))
        if np.linalg.norm(np.cross(u, v)) <= _EPS * np.linalg.norm(u) * np.linalg.norm(v):
            return ()
        return tuple((uv, _eval(p, uv, 0)[0]) for uv in uvs)

    first, second = sites(a, left), sites(b, right)
    if not first or not second:
        return None
    pairs = tuple(
        Contact(
            _site(a.source.surface, a.source.chart, uv, p),
            _site(b.source.surface, b.source.chart, st, q),
            float(np.hypot.reduce(_delta(a.source.surface, b.source.surface, p, q))),
        )
        for (uv, p), (st, q) in zip(first, second, strict=True)
    )
    error = max(error, max(q.distance for q in pairs))
    if error <= tol:
        return CoincidentRegion(pairs, float(error))
    return None


def _affine(net, limit):
    """Validate an affine map of the unit square at every coefficient."""
    if np.any(net[..., 3] != net[0, 0, 3]) or net[0, 0, 3] <= 0:
        return None
    p = net[..., :3] / net[0, 0, 3]
    origin = p[0, 0]
    basis = np.array([p[-1, 0] - origin, p[0, -1] - origin])
    if np.linalg.matrix_rank(basis) != 2:
        return None
    u = np.linspace(0, 1, p.shape[0])[:, None, None]
    v = np.linspace(0, 1, p.shape[1])[None, :, None]
    error = np.linalg.norm(p - origin - u * basis[0] - v * basis[1], axis=2).max()
    if error <= limit:
        return origin, basis, error
    return None


def _clip(poly):
    """Clip (u,v,s,t) vertices of the first rectangle to the second."""
    for k in (2, 3):
        for end in (0, 1):
            result = []
            prev = poly[-1]
            for row in poly:
                inside = row[k] >= 0 if end == 0 else row[k] <= 1
                before = prev[k] >= 0 if end == 0 else prev[k] <= 1
                if inside != before:
                    cut = prev + (row - prev) * ((end - prev[k]) / (row[k] - prev[k]))
                    cut[k] = end
                    result.append(cut)
                if inside:
                    result.append(row)
                prev = row
            if len(result) < 3:
                return None
            poly = np.asarray(result)
    poly = np.clip(poly, 0, 1)
    poly = poly[np.max(abs(poly - np.roll(poly, 1, axis=0)), axis=1) > _EPS]
    for x, y in (poly[:, :2].T, poly[:, 2:].T):
        if abs(x @ np.roll(y, 1) - y @ np.roll(x, 1)) <= _EPS:
            return None
    return poly


def _planar(a, b, first, second, limit, tol):
    p, u, ex = first
    q, v, ey = second
    # Transform the first square affinely into the second chart.
    delta = p - q + _CORNERS @ u
    st = delta @ np.linalg.pinv(v)
    error = ex + ey + np.linalg.norm(delta - st @ v, axis=1).max()
    if error > limit:
        return None
    poly = _clip(np.column_stack((_CORNERS, st)))
    if poly is None:
        return None
    x, y = poly[:, :2], poly[:, 2:]
    error = ex + ey + np.linalg.norm(p - q + x @ u - y @ v, axis=1).max()
    if error <= limit:
        return _region(a, b, x, y, error, tol)
    return None


def _difference(a, b, limit):
    """Bound (A_xyz B_w - B_xyz A_w)/(A_w B_w) in the Bernstein basis."""
    corners = (np.array([0, 0, -1, -1]), np.array([0, -1, 0, -1]))
    x, y = a[corners], b[corners]
    if np.any(x[:, 3] <= 0) or np.any(y[:, 3] <= 0):
        return np.inf
    if np.linalg.norm(x[:, :3] / x[:, 3:] - y[:, :3] / y[:, 3:], axis=1).max() > limit:
        return np.inf

    def factors(h):
        p, q = h.shape[0] - 1, h.shape[1] - 1
        return np.outer([comb(p, i) for i in range(p + 1)], [comb(q, j) for j in range(q + 1)])

    # All four components use the same binomial normalization, which
    # cancels when dividing each numerator coefficient by its weight.
    result = np.zeros((a.shape[0] + b.shape[0] - 1, a.shape[1] + b.shape[1] - 1, 4))
    v = b * factors(b)[..., None]
    for (i, j), factor in np.ndenumerate(factors(a)):
        row = a[i, j] * factor
        block = result[i : i + len(b), j : j + b.shape[1]]
        block += row * v[..., 3:]
        block[..., :3] -= row[3] * v[..., :3]
    if np.any(result[..., 3] <= 0):
        return np.inf
    return np.linalg.norm(result[..., :3] / result[..., 3:], axis=2).max()


def _chart_rect(p):
    lo, hi = _bounds(getattr(p.source.surface, "domain", _UNIT))
    return (_bounds(p.cell) - lo) / (hi - lo)


def _common(x, y):
    """Restrict to a common UV rectangle after independent knot insertion."""
    box = np.array([np.maximum(x[0], y[0]), np.minimum(x[1], y[1])])
    if np.any(box[1] - box[0] <= _EPS):
        return None
    return tuple((box - z[0]) / (z[1] - z[0]) for z in (x, y))


def _restrict(net, edges):
    return _subnet(net, _UNIT, Cell(*edges.T.ravel()))


def _one_to_one(p):
    """A finer enclosure can separate tangent directions on weighted nets."""
    if _injective((p.du,), (p.dv,)):
        return True
    children = p.children
    return bool(children) and _injective(
        tuple(c.du for c in children), tuple(c.dv for c in children)
    )


def _rectangle(a, b, x, y, limit, tol):
    """Try the eight signed permutations of local and whole-chart UV."""
    rect_a, rect_b = _chart_rect(a), _chart_rect(b)
    for swap, rev_u, rev_v in product((False, True), repeat=3):
        flip = np.array([rev_u, rev_v])
        other = y.swapaxes(0, 1) if swap else y
        other = other[::-1] if rev_u else other
        other = other[:, ::-1] if rev_v else other
        rect = rect_b[:, ::-1] if swap else rect_b
        rect = np.where(flip, 1 - rect[::-1], rect)
        uv = st = _CORNERS
        error = _difference(x, other, limit)
        if error > limit:
            if np.array_equal(rect_a, rect):
                continue
            match = _common(rect_a, rect)
            if match is None:
                continue
            first, second = match
            error = _difference(_restrict(x, first), _restrict(other, second), limit)
            if error > limit:
                continue
            uv = first[0] + _CORNERS * (first[1] - first[0])
            st = second[0] + _CORNERS * (second[1] - second[0])
        complete = (np.array_equal(uv, _CORNERS) and _one_to_one(b)) or (
            np.array_equal(st, _CORNERS) and _one_to_one(a)
        )
        st = np.where(flip, 1 - st, st)
        region = _region(a, b, uv, st[:, ::-1] if swap else st, error, tol)
        if region:
            return region, complete
    return None, False


def same_geometry(a, b):
    """Sufficient identity check for two independent copies of a cage.

    Compare the actual basis, weights and detail handles. Equal control
    positions alone do not guarantee equal parameterizations.
    """
    if a is b or type(a) is not type(b) or not isinstance(a, (SplineMesh, SplinePanel)):
        return False
    if not np.array_equal(a._origin, b._origin) or a._values.keys() != b._values.keys():
        return False
    if not all(np.array_equal(x, b._values[k]) for k, x in a._values.items()):
        return False
    if isinstance(a, SplinePanel):
        return (
            a.degree == b.degree
            and a.segments == b.segments
            and a._layout.factors == b._layout.factors
        )

    if (
        a.faces != b.faces
        or a.corner_rule != b.corner_rule
        or tuple(a._details) != tuple(b._details)
    ):
        return False
    for key, x in a._details.items():
        y = b._details[key]
        if (
            x.handles != y.handles
            or x.windows != y.windows
            or x.donors != y.donors
            or x.gain != y.gain
        ):
            return False
        if x.lr is not y.lr and (
            x.lr is None
            or y.lr is None
            or x.lr.ids != y.lr.ids
            or x.lr.scales != y.lr.scales
            or x.lr.layout.mesh.lines != y.lr.layout.mesh.lines
        ):
            return False
    return True


def identity_region(p, tol):
    """Report a full cell once when both inputs use an identical map."""
    return _region(p, p, _CORNERS, _CORNERS, 0.0, tol)


def coincidence(a, b, tol):
    """Recognize shared regions. Never infer an area from point samples."""
    if a.source.details or b.source.details:
        return None, False

    def local(p):
        net = p.nets[0, 0].copy()
        net[..., :3] += (p.source.origin - a.source.origin) * net[..., 3:]
        return net / np.max(np.abs(net[..., 3]))

    x, y = local(a), local(b)
    limit = min(tol, 8 * _EPS * max(a.size, b.size))
    first, second = _affine(x, limit), _affine(y, limit)
    if first is not None and second is not None:
        region = _planar(a, b, first, second, limit, tol)
        return region, region is not None
    return _rectangle(a, b, x, y, limit, tol)
