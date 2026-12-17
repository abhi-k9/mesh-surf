"""Directional response of a common translation at fixed native samples."""

from itertools import islice
from sys import maxsize
from typing import NamedTuple

import numpy as np

from ._motion import motion_limits
from ._spatial import count


class TranslationLimits(NamedTuple):
    """Per-site boundary fractions for an ideal common translation.

    A returned fraction is a diagnostic. The strict area boundary may
    itself be singular. Always guard the resulting rounded plan.
    """

    fraction: np.ndarray
    reason: np.ndarray


class TranslationExtrema(NamedTuple):
    """Per-site area extrema before rounding, including both endpoints."""

    min_area_ratio: np.ndarray
    min_area_fraction: np.ndarray
    max_area_ratio: np.ndarray
    min_projected_area_ratio: np.ndarray
    max_angle: np.ndarray


class TranslationResponse(NamedTuple):
    """Sampled endpoint response to one common control displacement.

    Ratios use the starting oriented area vector. Rotation is in radians.
    At opted-in cubic poles the area vector uses limiting spokes.
    """

    normal: np.ndarray
    projected_area_ratio: np.ndarray
    area_ratio: np.ndarray
    angle: np.ndarray


def _translation(translation, *, batch=False):
    if np.iscomplexobj(translation):
        raise ValueError("translation must be a finite XYZ displacement")
    d = np.asarray(translation, dtype=float)
    if d.shape[-1:] != (3,) or (not batch and d.ndim != 1) or not np.isfinite(d).all():
        raise ValueError("translation must be a finite XYZ displacement")
    return d


def _response(g, n, d):
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        projection = 1 + np.sum(g * d, axis=-1)
        transverse = -np.sum(n * d, axis=-1, keepdims=True) * g
        vector = projection[..., None] * n + transverse
        area = np.hypot.reduce(vector, axis=-1)
        scale = 1 + np.hypot.reduce(g, axis=-1) * np.hypot.reduce(d, axis=-1)
        if np.any(area <= 128 * np.finfo(float).eps * scale):
            raise ValueError("singular or unresolved translated tangent frame")
        angle = np.arctan2(np.hypot.reduce(transverse, axis=-1), projection)
        return TranslationResponse(vector / area[..., None], projection, area, angle)


class TranslationSites:
    """Response of one selection at a fixed grid of sites on one chart."""

    def __init__(self, field, *args, side="++", allow_poles=False):
        self._field = field
        self._gradient, self._normal, self._value = field._response(
            args, side, allow_poles, with_value=True
        )

    @property
    def stale(self):
        return self._field.stale

    @property
    def values(self):
        """Copy of the scalar selection influence at each site."""
        self._field._check()
        return self._value.copy()

    @property
    def gradients(self):
        """Copy of the tangent gradient in inverse model units."""
        self._field._check()
        return self._gradient.copy()

    @property
    def shape(self):
        """Broadcast grid shape before any translation batch axes."""
        return self._normal.shape[:-1]

    def _batch(self, translation):
        self._field._check()
        d = _translation(translation, batch=True)
        return d.reshape(d.shape[:-1] + (1,) * len(self.shape) + (3,))

    def _rates(self, translation):
        """At fraction t the relative area coordinates are (1 + t p, t q)."""
        d = self._batch(translation)
        with np.errstate(all="ignore"):
            p = np.sum(d * self._gradient, axis=-1)
            q = abs(np.sum(d * self._normal, axis=-1)) * np.hypot.reduce(self._gradient, axis=-1)
        if not (np.isfinite(p).all() and np.isfinite(q).all()):
            raise ValueError("area components exceed floating-point range")
        return p, q

    def projected_limit(self, translation, *, min_area_ratio=0.0):
        """First projected-area threshold, clipped to the requested drag."""
        _, area, _ = motion_limits(np.pi / 2, min_area_ratio, None)
        p, _ = self._rates(translation)
        return _projected(p, area)

    def angle_limit(self, translation, *, max_angle=np.pi / 2):
        """First angular threshold, capped at loss of positive projection."""
        angle, _, _ = motion_limits(max_angle, 0, None)
        return _angular(*self._rates(translation), angle)

    def growth_limit(self, translation, *, max_area_ratio):
        """Length fraction before reaching the unsigned growth limit."""
        _, _, cap = motion_limits(np.pi / 2, 0, max_area_ratio)
        return _growth(*self._rates(translation), cap)

    def limits(self, translation, *, min_area_ratio=0.0, max_angle=np.pi / 2, max_area_ratio=None):
        """Clip candidate translations to the first sampled design boundary."""
        angle, area, cap = motion_limits(max_angle, min_area_ratio, max_area_ratio)
        p, q = self._rates(translation)
        a = _projected(p, area)
        b = _angular(p, q, angle)
        c = _growth(p, q, cap)
        fraction = np.minimum(np.minimum(a, b), c)
        # Compression is strict. The angular and growth limits are inclusive.
        reason = np.where(
            (fraction == 1) & (p > area - 1),
            "full",
            np.where(fraction == a, "area", np.where(fraction == b, "angle", "growth")),
        )
        return TranslationLimits(fraction, reason)

    def limiting_fraction(self, translation, **limits):
        """Reduce over only the site axes. An empty grid gives no restriction."""
        f = self.limits(translation, **limits).fraction
        axes = tuple(range(f.ndim - len(self.shape), f.ndim))
        return np.min(f, axis=axes, initial=1.0)

    def limit_motion(self, translation, *, steps=8, **options):
        """Use samples only to suggest a trial. Verify the rounded plan globally."""
        move = self._field.plan_translation(translation)
        if "initial_fraction" in options:
            raise ValueError("translation sites already supply the initial fraction")
        limits = {
            k: options[k] for k in ("min_area_ratio", "max_angle", "max_area_ratio") if k in options
        }
        fraction = float(self.limiting_fraction(translation, **limits))
        # Aim one bisection step inside the boundary to leave room for
        # strict inequalities and rounding. Keep the usual trial budget.
        steps = count(steps, "steps")
        if 0 < fraction < 1:
            fraction *= 1 - 2.0 ** (-min(40, steps + 5))
        return move.limit_motion(steps=steps, initial_fraction=fraction, **options)

    def extrema(self, translation):
        """Extrema at each prepared site, including intermediate collapses."""
        p, q = self._rates(translation)
        with np.errstate(over="ignore"):
            speed = np.hypot(p, q)
        if not np.isfinite(speed).all():
            raise ValueError("area speed exceeds floating-point range")
        # Minimize distance to the origin on a segment in the area plane.
        # Normalize twice to avoid squaring a large speed.
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            t = np.where(p < 0, np.minimum(1, (-p / speed) / speed), 0.0)
        # At an interior closest point the distance is the absolute
        # determinant of the endpoint vectors divided by path speed.
        inside = (t > 0) & (t < 1)
        minimum = np.where(inside, q / np.where(inside, speed, 1), np.hypot(1 + t * p, t * q))
        maximum = np.maximum(1, np.hypot(1 + p, q))
        # Polar angle evolves monotonically with derivative q / area².
        # A normalized direction cannot pass continuously through zero.
        angle = np.where(minimum > 128 * np.finfo(float).eps, np.arctan2(q, 1 + p), np.inf)
        return TranslationExtrema(minimum, t, maximum, 1 + np.minimum(p, 0), angle)

    def deformation(self, translation):
        """Tangent maps and stretches for one or more common translations."""
        from ._strain import _deformation

        d = self._batch(translation)
        with np.errstate(over="ignore", invalid="ignore"):
            D = d[..., :, None] * self._gradient[..., None, :]
        if not np.isfinite(D).all():
            raise ValueError("displacement gradient exceeds floating-point range")
        n = np.broadcast_to(self._normal, D.shape[:-1]).copy()
        return _deformation(D, n)

    def area_gradient(self, translation):
        """Derivative of the endpoint area ratio with respect to XYZ."""
        n = self.response(translation).normal
        a, b = self._normal, self._gradient
        # J = a bᵀ - b aᵀ maps a translation to an area-vector change.
        return np.sum(n * a, axis=-1, keepdims=True) * b - np.sum(n * b, axis=-1, keepdims=True) * a

    @property
    def area_vector_jacobian(self):
        """Constant derivative of the area vector in starting area units."""
        self._field._check()
        n, g = self._normal, self._gradient
        return n[..., :, None] * g[..., None, :] - g[..., :, None] * n[..., None, :]

    def normal_jacobian(self, translation):
        """Derivative of endpoint normal with respect to XYZ translation."""
        r = self.response(translation)
        skew = self.area_vector_jacobian
        # Orthogonal projection onto the new tangent plane differentiates
        # normalization. Candidate axes broadcast against the site grid.
        radial = np.sum(r.normal[..., :, None] * skew, axis=-2)
        return (skew - r.normal[..., :, None] * radial[..., None, :]) / r.area_ratio[
            ..., None, None
        ]

    def area_hessian(self, translation):
        """Second derivative of the endpoint area ratio, in inverse length squared."""
        jacobian = self.normal_jacobian(translation)
        # Hessian = Jᵀ times the derivative of the unit area vector.
        with np.errstate(over="ignore", invalid="ignore"):
            h = self.area_vector_jacobian.swapaxes(-1, -2) @ jacobian
        if not np.isfinite(h).all():
            raise ValueError("area Hessian exceeds floating-point range")
        return 0.5 * h + 0.5 * h.swapaxes(-1, -2)

    def normal_change(self, translation):
        """First-order change in the normal for each XYZ increment."""
        d = self._batch(translation)
        with np.errstate(over="ignore", invalid="ignore"):
            value = -np.sum(d * self._normal, axis=-1, keepdims=True) * self._gradient
        if not np.isfinite(value).all():
            raise ValueError("normal change exceeds floating-point range")
        return value

    def offset(self, translation):
        """Position change with translation axes before the site axes."""
        d = self._batch(translation)
        with np.errstate(over="ignore"):
            result = self._value[..., None] * d
        if not np.isfinite(result).all():
            raise ValueError("offset exceeds floating-point range")
        return result

    def iter_responses(self, translations, *, batch_size=16):
        """Yield one response per chunk of a flat iterable of XYZ triples."""
        size = count(batch_size, "batch_size")
        if not 0 < size <= maxsize:
            raise ValueError("invalid batch_size")
        self._field._check()
        source = iter(translations)
        while chunk := list(islice(source, size)):
            if np.shape(chunk) != (len(chunk), 3):
                raise ValueError("expected a sequence of XYZ triples")
            yield self.response(chunk)

    def response(self, translation):
        """Evaluate a common increment without reevaluating the spline."""
        d = self._batch(translation)
        try:
            return _response(self._gradient, self._normal, d)
        except FloatingPointError as exc:
            raise ValueError("translation response exceeds floating-point range") from exc


def _projected(p, area):
    with np.errstate(over="ignore"):
        return np.minimum(1, (1 - area) / np.where(p < 0, -p, 1 - area))


def _angular(p, q, angle):
    if angle == np.pi / 2:
        return _projected(p, 0)
    if angle == 0:
        return np.where(q > 0, 0.0, _projected(p, 0))
    s, c = np.sin(angle), np.cos(angle)
    # t q cos(angle) <= (1+t p) sin(angle).
    scale = np.maximum(1, np.maximum(abs(p), q))
    lhs = (q / scale) * c - (p / scale) * s
    rhs = s / scale
    return np.where(lhs > rhs, rhs / np.where(lhs > rhs, lhs, 1), 1.0)


def _growth(p, q, cap):
    if cap == np.inf:
        return np.ones_like(p)
    # Solve |(1,0)+t(p,q)|=cap. Work in distance along a unit
    # direction, rationalizing the positive root for outward motion.
    scale = np.maximum(abs(p), q)
    den = np.where(scale > 0, scale, 1.0)
    x, y = p / den, q / den
    speed = np.hypot(x, y)
    u = x / np.where(speed > 0, speed, 1.0)
    with np.errstate(over="ignore", under="ignore"):
        r = np.hypot(u, np.sqrt(cap - 1) * np.sqrt(cap + 1))
        outward = (cap - 1) * ((cap + 1) / np.where(u > 0, r + u, 1.0))
        distance = np.where(u > 0, outward, r - u)
        fraction = (distance / den) / np.where(speed > 0, speed, 1.0)
    return np.where(scale == 0, 1.0, np.minimum(1.0, fraction))
