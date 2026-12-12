"""Regular G1 sectors for extraordinary vertices, in homogeneous coordinates."""

from functools import cache
from math import comb

import numpy as np

from ._bounds import Bounds


@cache
def elevation(degree, target):
    """Bernstein degree elevation matrix."""
    return np.array(
        [
            [
                comb(degree, j) * comb(target - degree, i - j) / comb(target, i)
                if 0 <= i - j <= target - degree
                else 0.0
                for j in range(degree + 1)
            ]
            for i in range(target + 1)
        ]
    )


def regularize(nets):
    """Build one quintic corner per incident sector, ordered around the pole.

    The radial traces R are quartic. Across each spoke the sum of the
    inward derivatives is 2 c (1-s)^2 R'(s). The two outer rows stay
    unchanged under elevation. See research/connected-cages/regular.md for masks.
    """
    n = len(nets)
    theta = 2 * np.pi * np.arange(n) / n
    c = np.cos(theta[1])
    pole = nets[0, 0, 0]
    rim = nets[:, 3, 0]
    bend = rim.mean(axis=0) - pole
    center = pole + 0.06 * bend
    tangent = 1.35 * (nets[:, 2, 0] - pole)

    # Sample one quadratic form along all the spoke directions. At valence
    # three the second harmonic aliases the tangent, so use only the mean.
    anisotropy = np.zeros_like(tangent)
    if n > 4:
        modes = np.stack((np.cos(2 * theta), np.sin(2 * theta)), axis=1)
        anisotropy = modes @ (modes.T @ rim) / n
    normal_part = 0.55 * bend + anisotropy
    twist = 0.55 * c * bend + (anisotropy + np.roll(anisotropy, -1, axis=0)) / (2 * c)

    trace = np.stack(
        (
            np.broadcast_to(center, tangent.shape),
            center + tangent / 4,
            center + (2 / 3) * tangent + normal_part / 12,
            0.75 * nets[:, 2, 0] + 0.25 * rim,
            rim,
        ),
        axis=1,
    )
    radial = elevation(4, 5) @ trace
    # Multiply the cubic derivative by (1-s)^2 in Bernstein form.
    along = np.zeros_like(radial)
    along[:, :4] = 4 * np.diff(trace, axis=1) * np.array([1, 0.6, 0.3, 0.1])[None, :, None]

    lift = elevation(3, 5)
    base = np.einsum("ai,bj,nijk->nabk", lift, lift, nets, optimize=True)
    result = base.copy()
    tension = 1.2 if n == 3 else 0.6
    a = np.array([0.7 + tension, 0.3 + tension / 2])[:, None]
    b = np.array([0.2, 0.1])[:, None]
    # Compute each trace exactly once. Both neighbors receive the same row.
    result[:, :4, 0] = radial[:, :4]
    result[:, 0, :4] = np.roll(radial[:, :4], -1, axis=0)
    result[:, 1, 1] = center + (tangent + np.roll(tangent, -1, axis=0)) / 5 + twist / 25

    for axis, step in ((1, 1), (2, -1)):
        # The transverse part changes sign across the spoke. Its value and
        # derivative at zero enforce the prescribed tangent and twist.
        side = np.roll(tangent, -step, axis=0) - c * tangent
        mixed = (twist if step == 1 else np.roll(twist, 1, axis=0)) - c * normal_part
        inward = c * along[:, 2:4] + a * side[:, None] + b * mixed[:, None]
        row = radial[:, 2:4] + inward / 5
        if step == -1:
            row = np.roll(row, -1, axis=0)
        original = base.swapaxes(1, axis)
        result.swapaxes(1, axis)[:, 2:4, 1] = row + (original[:, 2:4, 1] - original[:, 2:4, 0])

    if result.min() < 0 or not np.allclose(result.sum(axis=-1), 1, rtol=0, atol=1e-13):
        raise ValueError("regular corner would violate the positive basis constraint")
    return result


def detail_coordinates(u, v, corner, cosine, order=0, *, g2=False):
    """Shear smooth detail coordinates to obey the base spoke condition.

    In local half-cell coordinates add c (1-s)^2 (1-2t)_+^3 st/(s+t)
    to s, and interchange s,t for the other component. For G2 replace
    (1-s)^2 by (1+3s)(1-s)^3 to retain the outer two-jet. All profiles are
    constant or zero in a neighborhood of the pole, so no derivatives of
    the map itself are required there.
    """
    a, b = corner
    x, y = 1 - 2 * a, 1 - 2 * b
    s, t = 2 * x * (u - a), 2 * y * (v - b)
    r = s + t
    if isinstance(r, Bounds):
        # Bound the removable quotient by monotonicity in both parameters.
        # Where the pole is included, the profile derivatives vanish locally.
        inv = Bounds(1 / r.hi, 1 / np.maximum(r.lo, 1e-155))
        h = Bounds(s.lo * (t.lo * inv.hi), s.hi * (t.hi * inv.lo))

        def share(p, q):
            low = p.lo / np.maximum(p.lo + q.hi, 1e-155)
            high = p.hi / np.maximum(p.hi + q.lo, 1e-155)
            return Bounds(low, high)

        rs, rt = share(s, t), share(t, s)
        mixed = rs * rt
    else:
        # Scale the quotient before multiplication to avoid squaring tiny radii.
        inv = np.divide(1.0, r, out=np.zeros_like(r), where=r > 1e-155)
        rs, rt = s * inv, t * inv
        h = s * rt
        mixed = h * inv if order == 2 else None

    def offset(p, q, sign, other, rp, rq):
        f = (1 + 3 * p) * (1 - p) ** 3 if g2 else (1 - p) ** 2
        z = 1 - 2 * q
        if isinstance(z, Bounds):
            z = Bounds(np.maximum(0.0, z.lo), np.maximum(0.0, z.hi))
        else:
            z = np.maximum(0.0, z)
        g = z**3
        delta = (cosine * sign / 2) * f * g * h
        if not order:
            return delta, ()
        hp, hq = rq**2, rp**2
        fp = -12 * p * (1 - p) ** 2 if g2 else -2 * (1 - p)
        gq = -6 * z**2
        dp = 1 + cosine * g * (fp * h + f * hp)
        dq = cosine * sign * other * f * (gq * h + g * hq)
        if order == 1:
            return delta, (dp, dq)
        hpp, hpq, hqq = -2 * hp * inv, 2 * mixed * inv, -2 * hq * inv
        fpp = -12 * (1 - p) * (1 - 3 * p) if g2 else 2
        pp = 2 * sign * cosine * g * (fpp * h + 2 * fp * hp + f * hpp)
        pq = 2 * other * cosine * (fp * (gq * h + g * hq) + f * (gq * hp + g * hpq))
        qq = 2 * sign * cosine * f * (24 * z * h + 2 * gq * hq + g * hqq)
        return delta, (dp, dq, pp, pq, qq)

    du, first = offset(s, t, x, y, rs, rt)
    dv, second = offset(t, s, y, x, rt, rs)
    return u + du, v + dv, first, second


def add_transformed(fields, extra, first, second):
    """Accumulate a homogeneous detail jet after the coordinate change."""
    fields[0, 0] += extra[0, 0]
    if not first:
        return
    xu, xv = (x[:, None] for x in first[:2])
    yv, yu = (y[:, None] for y in second[:2])
    dx, dy = extra[1, 0], extra[0, 1]
    fields[1, 0] += dx * xu + dy * yu
    fields[0, 1] += dx * xv + dy * yv
    if len(first) == 2:
        return
    xx, xy, yy = extra[2, 0], extra[1, 1], extra[0, 2]
    for k, (i, j, a, b, c, d) in enumerate(
        ((2, 0, xu, yu, xu, yu), (1, 1, xu, yu, xv, yv), (0, 2, xv, yv, xv, yv))
    ):
        fields[i, j] += (
            xx * a * c
            + xy * (a * d + b * c)
            + yy * b * d
            + dx * first[2 + k][:, None]
            + dy * second[4 - k][:, None]
        )
