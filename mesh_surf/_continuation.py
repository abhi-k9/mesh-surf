"""Differential geometry and local correction of a two-surface intersection."""

from bisect import bisect_left
from functools import cached_property
from typing import NamedTuple

import numpy as np

from ._intersect import Contact, SurfaceSite, _step

# Below this sine the cross product of two normals loses about half the
# significant digits of a double. Treat the direction as indeterminate.
_ANGLE = 8 * np.sqrt(np.finfo(float).eps)
_EPS = np.finfo(float).eps


def length(x):
    return np.hypot.reduce(x)


class Frame(NamedTuple):
    tangent: np.ndarray
    velocity: np.ndarray
    sine: float


class Sample:
    """Both first jets at a single trial point in four parameter dimensions."""

    def __init__(self, domain, x):
        self.domain = domain
        self.x = x
        a, b = domain.surfaces
        left, right = domain.args
        self.p, u, v = a._evaluate(*left, *x[:2], "++", 1)
        self.q, s, t = b._evaluate(*right, *x[2:], "++", 1)
        self.delta = self.q - self.p
        self.point = self.p + 0.5 * self.delta
        self.distance = length(self.delta)
        self.columns = np.array((u, v, s, t))
        self.speeds = np.hypot.reduce(self.columns, axis=1)

    @property
    def contact(self):
        def site(i, p):
            uv = self.x[2 * i : 2 * i + 2]
            return SurfaceSite(self.domain.charts[i], tuple(map(float, uv)), tuple(map(float, p)))

        return Contact(site(0, self.p), site(1, self.q), float(self.distance))

    @cached_property
    def frame(self):
        """Oriented unit tangent and both chart velocities, or a stop reason."""
        if not np.all(np.isfinite(self.speeds) & (self.speeds > 0)):
            return "singular"
        directions = self.columns / self.speeds[:, None]
        normals = np.cross(directions[::2], directions[1::2])
        scales = np.hypot.reduce(normals, axis=1)
        if min(scales) < _ANGLE:
            return "singular"
        n, m = normals / scales[:, None]
        cross = np.cross(n, m)
        sine = length(cross)
        if sine <= _ANGLE:
            return self._tangency(n, m, directions[0])
        tangent = cross / sine
        # Pull a unit world displacement back into each tangent basis.
        rhs = np.cross((n, m), tangent)
        a, b = np.sum(rhs.repeat(2, axis=0) * directions, axis=1).reshape(2, 2).T
        velocity = np.column_stack((b, -a)).ravel() / scales.repeat(2)
        velocity[np.abs(velocity) < 64 * _EPS] = 0
        return Frame(tangent, velocity / self.speeds, sine)

    def snapped(self, tol):
        """Land exactly on a nearly reached knot. Recheck the 3D residual."""
        x = self.x.copy()
        for k, cuts in enumerate(self.domain.cuts):
            i = bisect_left(cuts, x[k])
            if i and x[k] - cuts[i - 1] < cuts[i] - x[k]:
                i -= 1
            d = abs(x[k] - cuts[i])
            if d <= 1e-8 * self.domain.span[k] and d * self.speeds[k] <= tol:
                x[k] = cuts[i]
        if not np.array_equal(x, self.x):
            trial = Sample(self.domain, x)
            if trial.distance <= tol:
                return trial
        return self

    def _tangency(self, n, m, axis):
        """Compare signed second forms in one common orthonormal frame."""
        operators = []
        for i, surface in enumerate(self.domain.surfaces):
            uv = self.x[2 * i : 2 * i + 2]
            operators.append(surface.shape_operator(*self.domain.args[i], *uv))
        a, b = operators
        frame = np.array([axis, np.cross(n, axis)])
        form = frame @ (a - np.sign(n @ m) * b) @ frame.T
        lo, hi = np.linalg.eigvalsh(form)
        zero = _ANGLE * max(np.abs(a).max(), np.abs(b).max())
        if lo > zero or hi < -zero:
            return "isolated"
        if lo < -zero and hi > zero:
            return "branch"
        return "tangent"


def polish(sample, tol):
    """Refine a proximity witness before trusting the normals at contact.

    At a quadratic touch a gap of order tol can still have normals an angle
    of order sqrt(tol) apart. Iterate toward roundoff even inside tolerance.
    """
    domain = sample.domain
    for _ in range(30):
        if sample.distance == 0:
            break
        jac = sample.columns.T * (domain.span * [1, 1, -1, -1])
        params = (sample.x - domain.lo) / domain.span
        step = _step(jac, sample.delta, params) * domain.span
        x = np.clip(sample.x + step, domain.lo, domain.hi)
        if np.array_equal(sample.x, x):
            break
        trial = Sample(domain, x)
        if trial.distance >= sample.distance:
            break
        sample = trial
    if sample.distance <= tol:
        return sample.snapped(tol)
    return None


def correct(domain, x, tol, *, plane=None, fixed=None):
    """Solve X - Y = 0 with a normal-plane constraint or one fixed UV.

    Use tangent lengths for column scaling, so a short knot interval on
    just one axis does not dominate the linear solve. Failed predictions
    are retried by the marcher with a shorter step.
    """
    if fixed is None:
        normal, target = plane
    else:
        axis, value = fixed
        x[axis] = value
    previous = np.inf
    for _ in range(12):
        sample = Sample(domain, np.clip(x, domain.lo, domain.hi))
        error = 0.0 if fixed is not None else normal @ (target - sample.point)
        residual = max(sample.distance, abs(error))
        if residual <= tol:
            return sample
        if residual >= previous or np.any(sample.speeds == 0):
            break
        previous = residual
        matrix = np.empty((4, 4))
        matrix[:3] = sample.columns.T * [1, 1, -1, -1]
        if fixed is None:
            matrix[3] = 0.5 * (sample.columns @ normal)
        else:
            matrix[3] = 0
            matrix[3, axis] = sample.speeds[axis]
        try:
            delta = np.linalg.solve(matrix / sample.speeds, (*sample.delta, error))
        except np.linalg.LinAlgError:
            break
        x = sample.x + delta / sample.speeds
        if fixed is not None:
            x[axis] = value
        if not np.all(np.isfinite(x)):
            break
    return None
