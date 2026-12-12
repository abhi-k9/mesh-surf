"""Local equations for parallel normals at a shared position on two splines."""

from dataclasses import dataclass

import numpy as np

from ._bezier import Derivatives, rational_jet
from ._bounds import Bounds
from ._curvature import contact_form, shape_operator
from ._intersect import Contact, SurfaceSite, _side, _step
from ._mesh_bounds import add_details
from ._spatial import _EPS

_ANGLE = 8 * np.sqrt(np.finfo(float).eps)


@dataclass(frozen=True)
class SingularPoint:
    """Numerical tangency and candidate unit lines in the shared tangent plane."""

    contact: Contact
    kind: str
    directions: tuple[tuple[float, float, float], ...]
    normal_sine: float
    sides: tuple[str, str]


def _jet(p, uv):
    s = p.source
    args = () if s.chart is None else (s.chart,)
    return s.surface.derivatives(*args, *uv, side=_side(p, uv))


def _jet_box(p, frame):
    """Enclose all partials after recentering in a common tangent frame."""
    base = p.nets[0, 0][0, 0]
    anchor = base[:3] / base[3] if base[3] > 0 else np.zeros(3)
    fields = {}
    for key, net in p.nets.items():
        local = net.reshape(-1, 4).copy()
        local[:, :3] = (local[:, :3] - anchor * local[:, 3:]) @ frame
        fields[key] = Bounds(local.min(axis=0, keepdims=True), local.max(axis=0, keepdims=True))
    if p.source.details:
        add_details(fields, np.array([p.cell]), anchor[None], frame[None], *p.source.details)
    w = fields[0, 0].lo
    w[0, 3] = max(w[0, 3], p.source.weight_floor)
    return Derivatives(*(v[0] for v in rational_jet(lambda i, j: fields[i, j], 2)))


def _cross(a, b):
    i, j = [1, 2, 0], [2, 0, 1]
    return a[i] * b[j] - a[j] * b[i]


def _system(a, b, scale, size):
    """Jacobian of (X-Y, N_X dot Y_s, N_X dot Y_t), for points or boxes.

    Scale the model by size and each parameter by a fixed partial length.
    Keep the cross product unnormalized so the same operations work on
    intervals. The two extra equations vanish for either normal orientation.
    """

    def scaled(jet, i):
        r, s = scale[i : i + 2]
        return (
            jet.du * r,
            jet.dv * s,
            jet.duu * r * r * size,
            jet.duv * r * s * size,
            jet.dvv * s * s * size,
        )

    u, v, uu, uv, vv = scaled(a, 0)
    s, t, ss, st, tt = scaled(b, 2)
    n = _cross(u, v)
    nu = _cross(uu, v) + _cross(u, uv)
    nv = _cross(uv, v) + _cross(u, vv)
    cols = (u, v, -s, -t)
    rows = tuple(tuple(d[k] for d in cols) for k in range(3)) + (
        ((nu * s).sum(), (nv * s).sum(), (n * ss).sum(), (n * st).sum()),
        ((nu * t).sum(), (nv * t).sum(), (n * st).sum(), (n * tt).sum()),
    )
    if isinstance(n, Bounds):
        lo = np.array([[v.lo for v in row] for row in rows])
        hi = np.array([[v.hi for v in row] for row in rows])
        return Bounds(lo, hi)
    residual = np.array([*((a.point - b.point) / size), n @ s, n @ t])
    return residual, np.array(rows)


class _State:
    def __init__(self, pair, x):
        self.pair, self.x = pair, x
        self.a, self.b = _jet(pair[0], x[:2]), _jet(pair[1], x[2:])
        self.distance = np.hypot.reduce(self.a.point - self.b.point)
        columns = np.array([self.a.du, self.a.dv, self.b.du, self.b.dv])
        speeds = np.hypot.reduce(columns, axis=1)
        self.regular = False
        if not np.all(np.isfinite(speeds) & (speeds > 0)):
            return
        self.scale = 1 / speeds
        directions = columns * self.scale[:, None]
        normals = np.cross(directions[::2], directions[1::2])
        lengths = np.hypot.reduce(normals, axis=1)
        if min(lengths) <= _ANGLE:
            return
        self.regular = True
        self.n, self.m = normals / lengths[:, None]
        self.sine = np.hypot.reduce(np.cross(self.n, self.m))
        self.size = max(p.size for p in pair)
        self.error = np.hypot(self.distance / self.size, self.sine)

    def result(self):
        def site(i, uv, jet):
            return SurfaceSite(
                self.pair[i].source.chart, tuple(map(float, uv)), tuple(map(float, jet.point))
            )

        contact = Contact(
            site(0, self.x[:2], self.a), site(1, self.x[2:], self.b), float(self.distance)
        )
        kind, lines = contact_form(
            shape_operator(self.a),
            shape_operator(self.b),
            self.n,
            self.m,
            self.a.du * self.scale[0],
            _ANGLE,
            floor=_ANGLE / self.size,
        )
        sides = (_side(self.pair[0], self.x[:2]), _side(self.pair[1], self.x[2:]))
        return SingularPoint(
            contact, kind, tuple(tuple(map(float, d)) for d in lines), float(self.sine), sides
        )


def _unique(state):
    """A common left inverse up to a strict contraction implies injectivity."""
    # Rotate the coefficients before taking intervals. Otherwise a large
    # tangent range can spill into the normal direction on tilted models.
    axis = state.a.du * state.scale[0]
    frame = np.column_stack((axis, np.cross(state.n, axis), state.n))
    a, b = (_jet_box(p, frame) for p in state.pair)
    j = _system(a, b, state.scale, state.size)
    center = 0.5 * (j.lo + j.hi)
    radius = 0.5 * (j.hi - j.lo)
    if not np.isfinite(center).all():
        return False
    inverse = np.linalg.pinv(center)
    error = np.abs(np.eye(4) - inverse @ center) + np.abs(inverse) @ (
        radius + _EPS * (1 + j.max_abs())
    )
    return np.max(error.sum(axis=1)) < 0.99


def locate(a, b, tol):
    """Bounded, damped Gauss-Newton for an isolated contact or a branch."""
    lo, hi = np.array([a.cell, b.cell]).reshape(4, 2).T
    span = hi - lo
    state = _State((a, b), lo + 0.5 * span)
    if not state.regular:
        return None, False
    for _ in range(48):
        if state.error == 0:
            break
        f, j = _system(state.a, state.b, state.scale, state.size)
        if not np.isfinite(j).all():
            return None, False
        delta = _step(j, -f, (state.x - lo) / span) * state.scale * state.size
        if not np.isfinite(delta).all():
            break
        # A high-order touch can have a tiny residual while its curvature
        # still changes appreciably. Check the parameter correction as well.
        if (
            state.distance <= tol
            and state.error <= 8 * np.finfo(float).eps
            and np.all(abs(delta) <= _EPS * span)
        ):
            break
        improved = False
        for _ in range(7):
            x = np.clip(state.x + delta, lo, hi)
            if np.array_equal(x, state.x):
                break
            trial = _State((a, b), x)
            if trial.regular and trial.error < state.error:
                state = trial
                improved = True
                break
            delta *= 0.5
        if not improved:
            break
    if state.distance > min(tol, 8 * _EPS * state.size) or state.sine > 8 * _EPS:
        return None, False
    result = state.result()
    return result, result.kind != "tangent" and _unique(state)
