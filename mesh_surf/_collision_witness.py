"""Measured spline contacts during control motion."""

from dataclasses import dataclass

import numpy as np

from ._intersect import Contact, _delta, _eval, _site


@dataclass(frozen=True)
class CollisionWitness:
    """Two distinct evaluated sites at one common drag fraction."""

    fraction: float
    contact: Contact


def _jet(p, uv, t):
    start = _eval(p.start, uv)
    end = _eval(p.end, uv)
    return (*((1 - t) * x + t * y for x, y in zip(start, end)), end[0] - start[0])


def probe(a, b, interval, tol):
    t = sum(interval) * 0.5
    u, v = (np.mean(np.reshape(p.start.cell, (2, 2)), axis=1) for p in (a, b))
    first, second = a.start.source, b.start.source
    x = _jet(a, u, t)[0]
    y = _jet(b, v, t)[0]
    distance = np.hypot.reduce(_delta(first.surface, second.surface, x, y))
    if distance <= tol:
        return CollisionWitness(
            t,
            Contact(
                _site(first.surface, first.chart, u, x),
                _site(second.surface, second.chart, v, y),
                float(distance),
            ),
        )
    return None
