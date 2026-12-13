"""Independent decimal distances to rational Bézier surfaces with straight rulings."""

from decimal import Decimal, localcontext
from math import comb

from numpy.polynomial import Polynomial

ZERO, ONE = Decimal(0), Decimal(1)


def _derivative(p):
    # Polynomial.deriv and __call__ apply a float domain transform.
    return Polynomial([i * x for i, x in enumerate(p.coef) if i] or [ZERO])


def _value(p, t):
    result = ZERO
    for x in reversed(p.coef):
        result = result * t + x
    return result


def _roots(p):
    """Bracket sign changes between successive extrema on the unit interval."""
    if p.degree() == 0:
        return
    left = ZERO
    start = _value(p, left)
    for right in (*_roots(_derivative(p)), ONE):
        end = _value(p, right)
        if not end:
            yield right
        elif start * end < 0:
            a, b = left, right
            for _ in range(120):
                mid = (a + b) / 2
                value = _value(p, mid)
                if not value:
                    break
                if value * start > 0:
                    a = mid
                else:
                    b = mid
            yield mid
        left, start = right, end


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def _decimal(x):
    return Decimal.from_float(float(x))


def distance(controls, weights, query):
    """Minimize |A(u) + v B(u)| / W(u) for a noncollapsed ruled patch.

    Both ends of each ruling have the same weight. Use the original float
    inputs directly, independent of the spline evaluator and its UV search.
    """
    with localcontext() as ctx:
        ctx.prec = 80
        n = len(controls) - 1
        u, complement = Polynomial([ZERO, ONE]), Polynomial([ONE, -ONE])
        terms = [
            (u**i) * (complement ** (n - i)) * (_decimal(w) * comb(n, i))
            for i, w in enumerate(weights)
        ]
        w = sum(terms)

        def curve(j):
            return [
                sum(
                    t * (_decimal(c[j, k]) - _decimal(query[k]))
                    for t, c in zip(terms, controls, strict=True)
                )
                for k in range(3)
            ]

        a, c = curve(0), curve(1)
        b = [y - x for x, y in zip(a, c, strict=True)]
        aa, ab, bb = _dot(a, a), _dot(a, b), _dot(b, b)
        # At a fixed u, clamp v = -ab / bb. The three squared-distance
        # branches meet with equal first derivative where v hits 0 or 1.
        candidates = [ZERO, ONE]
        for num, den in ((aa, w * w), (_dot(c, c), w * w), (aa * bb - ab * ab, w * w * bb)):
            stationary = _derivative(num) * den - num * _derivative(den)
            candidates.extend(_roots(stationary))

        def at(t):
            v = max(ZERO, min(ONE, -_value(ab, t) / _value(bb, t)))
            d = [_value(x, t) + v * _value(y, t) for x, y in zip(a, b, strict=True)]
            return _dot(d, d).sqrt() / _value(w, t)

        return min(map(at, candidates))
