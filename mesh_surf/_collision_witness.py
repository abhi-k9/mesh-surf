"""Measured spline contacts during control motion."""

from dataclasses import dataclass

import numpy as np

from ._intersect import Contact, _delta, _eval, _site


@dataclass(frozen=True)
class CollisionWitness:
    """Two distinct evaluated sites at one common drag fraction."""

    fraction: float
    contact: Contact
    interval: tuple[float, float]
    separation: tuple[float, float, float]


def _jet(p, uv, t):
    start = _eval(p.start, uv)
    end = start if p.start is p.end else _eval(p.end, uv)
    return (*((1 - t) * x + t * y for x, y in zip(start, end)), start[0], end[0])


def probe(a, b, interval, tol):
    sample = closest(a, b, interval, tol)
    return sample if sample.contact.distance <= tol else None


def _bounded_step(jac, residual, z):
    """Box-constrained linearized least squares with active-bound release."""
    scale = max(np.max(abs(jac)), np.max(abs(residual)))
    if scale == 0:
        return np.zeros_like(z)
    matrix, rhs = jac / scale, residual / scale
    x = z.copy()
    side = np.zeros(len(x))
    for _ in range(24):
        free = side == 0
        error = rhs - matrix @ (x - z)
        direction = np.zeros_like(x)
        if free.any():
            direction[free] = np.linalg.lstsq(matrix[:, free], error, rcond=None)[0]
        # Travel only to the first bound. Clipping an unconstrained step
        # independently on each axis can lose the descent direction.
        end = x + direction
        hit = (end < 0) | (end > 1)
        if hit.any():
            boundary = (direction > 0).astype(float)
            ratio = np.full(len(x), np.inf)
            ratio[hit] = (boundary[hit] - x[hit]) / direction[hit]
            k = np.argmin(ratio)
            x = np.clip(x + ratio[k] * direction, 0.0, 1.0)
            x[k] = boundary[k]
            side[k] = 1 if x[k] == 0 else -1
            continue
        x = end
        violation = side * (matrix.T @ (rhs - matrix @ (x - z)))
        if violation.max() <= 64 * np.finfo(float).eps:
            break
        side[np.argmax(violation)] = 0
    return x - z


def closest(a, b, interval=(0.0, 1.0), tol=0.0):
    """Damped least squares in a pair of unit squares and one shared time."""
    low, high = np.array([*a.start.cell, *b.start.cell, *interval]).reshape(5, 2).T
    span = high - low
    first, second = a.start.source, b.start.source

    def evaluate(z):
        values = np.clip(np.where(z == 1, high, low + z * span), low, high)
        u, v, t = values[:2], values[2:4], float(values[-1])
        x, du, dv, x0, x1 = _jet(a, u, t)
        y, ds, dr, y0, y1 = _jet(b, v, t)
        # Subtract before interpolation to preserve a small relative
        # displacement during large common travel.
        r0 = _delta(second.surface, first.surface, y0, x0)
        r1 = _delta(second.surface, first.surface, y1, x1)
        residual = (1 - t) * r0 + t * r1
        jac = np.column_stack((du, dv, -ds, -dr, r0 - r1)) * span
        return np.hypot.reduce(residual), jac, residual, u, v, t, x, y

    z = np.full(5, 0.5)
    state = evaluate(z)
    for _ in range(24):
        distance, jac, residual, u, v, t, x, y = state
        if distance <= tol:
            break
        if not np.isfinite(jac).all():
            break
        try:
            step = _bounded_step(jac, residual, z)
        except np.linalg.LinAlgError:
            break
        if not np.isfinite(step).all():
            break
        before = state
        for _ in range(6):
            trial = np.clip(z + step, 0, 1)
            if np.array_equal(trial, z):
                break
            new = evaluate(trial)
            if new[0] < distance:
                z, state = trial, new
                break
            step *= 0.5
        if state is before:
            break
    distance, _, residual, u, v, t, x, y = state
    if not np.isfinite(distance):
        raise ValueError("distance exceeds floating-point range")
    return CollisionWitness(
        t,
        Contact(
            _site(first.surface, first.chart, u, x),
            _site(second.surface, second.chart, v, y),
            float(distance),
        ),
        interval,
        tuple(map(float, residual)),
    )
