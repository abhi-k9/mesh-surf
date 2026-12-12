"""Geometrically curvature-continuous sectors on a single irregular fan.

All polynomial operations act on the control stencils, before assigning
geometry or rational weights. See research/connected-cages/g2.md.
"""

import numpy as np

from ._corner import elevation


def _harmonic(values, phase):
    """First or second angular mode without constructing a dense Fourier matrix."""
    modes = np.stack((np.cos(phase), np.sin(phase)), axis=1)
    return (2 / len(phase)) * modes @ (modes.T @ values)


def _tilt_derivative(curve, cosine):
    """Multiply a sextic's derivative by c (1+3s)(1-s)^3 in Bernstein form."""
    # The quartic factor has Bernstein coefficients (1,1,0,0,0).
    d = 6 * cosine * np.diff(curve, axis=1)
    numer = np.array([1, 5, 10, 10, 5, 1])[:, None]
    denom = np.array([1, 9, 36, 84, 126, 126, 84])[:, None]
    out = np.zeros((len(d), 10, d.shape[-1]))
    out[:, :6] = d * (numer / denom[:6])
    out[:, 1:7] += d * (4 * numer / denom[1:])
    return out


def _spoke_data(nets):
    """Trace and symmetric transverse frame, oriented away from the pole."""
    n = len(nets)
    phase = 2 * np.pi * np.arange(n) / n
    c = np.cos(phase[1])
    pole = nets[0, 0, 0]
    near = nets[:, 2, 0]
    center = pole + 0.08 * (nets[:, 3, 0].mean(axis=0) - pole)
    tangent = (1.05 if n == 3 else 0.9) * _harmonic(near, phase)
    # At valence three, the second harmonic aliases the tangent.
    mode = 1.6 * _harmonic(near, 2 * phase) if n > 4 else np.zeros_like(tangent)
    bend = 2.2 * (near.mean(axis=0) - pole)
    pure = bend + mode
    mixed = c * bend + (mode + np.roll(mode, -1, axis=0)) / (2 * c)
    side = np.roll(tangent, -1, axis=0) - c * tangent
    slope = mixed - c * pure

    # Each original transverse mismatch vanishes to order three at s=1.
    # Retain the final three controls of each elevated curve at that end.
    other = np.roll(nets.swapaxes(1, 2), 1, axis=0)
    trace = elevation(3, 6) @ nets[:, :, 0]
    transverse = elevation(3, 6) @ (1.5 * (nets[:, :, 1] - other[:, :, 1]))
    second = elevation(3, 5) @ (3 * np.diff(nets + other, n=2, axis=2)[:, :, 0])

    # At zero R'''=12 R' and U'''=12 U' cancel the second derivative
    # of the quartic tilt. The two radial strips then agree through (2,2).
    trace[:, 0] = center
    trace[:, 1] = center + tangent / 6
    trace[:, 2] = center + tangent / 3 + pure / 30
    trace[:, 3] = center + 0.6 * tangent + pure / 10
    transverse[:, 0] = side
    transverse[:, 1] = side + slope / 6
    transverse[:, 2] = side + slope / 3
    transverse[:, 3] = side + 0.6 * slope
    second[:, :3] = ((np.roll(pure, -1, axis=0) + np.roll(pure, 1, axis=0)) / 2)[:, None]
    return trace, transverse, second, c


def curvature_continuous(nets):
    """Replace the two radial strips of each sector, keeping the outer two-jets."""
    trace, transverse, second, c = _spoke_data(nets)
    radial = elevation(6, 9) @ trace
    tilt = _tilt_derivative(trace, c)
    twist = 2 * _tilt_derivative(transverse, c)
    cross = elevation(6, 9) @ transverse
    mean = elevation(5, 9) @ second
    lift = elevation(3, 9)
    result = np.einsum("ai,bj,nijk->nabk", lift, lift, nets, optimize=True)
    for sign in (1, -1):
        # D± = a R' ± U and E± = V ± 2 a U'. Convert derivatives into
        # the first three Bernstein rows, with p=9 and p(p-1)=72.
        d = (tilt + sign * cross) / 9
        e = (mean + sign * twist) / 72
        strip = np.stack((radial, radial + d, radial + 2 * d + e), axis=2)
        if sign == 1:
            result[:, :7, :3] = strip[:, :7]
        else:
            # The first sector already set the common 3x3 pole block.
            result[:, :3, 3:7] = np.roll(strip[:, 3:7], -1, axis=0).swapaxes(1, 2)

    if result.min() < 0 or not np.allclose(result.sum(axis=-1), 1, rtol=0, atol=1e-13):
        raise ValueError("G2 corner would violate the positive basis constraint")
    return result
