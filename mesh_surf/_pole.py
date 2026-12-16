"""Bernstein tangent generators for injectivity near collapsed corner frames."""

from functools import lru_cache
from itertools import pairwise
from math import comb

import numpy as np


@lru_cache(maxsize=32)
def _pairs(p, q):
    """Collect antisymmetric product terms by their Bernstein index."""
    left, right, rows, factors = [], [], [], []
    for i in range(1, p + 1):
        for k in range(i):
            u = i + k - 1
            a = (i - k) * comb(p, i) * comb(p, k) / comb(2 * p - 2, u)
            for j in range(q + 1):
                for l in range(q + 1):
                    v = j + l
                    rows.append(u * (2 * q + 1) + v)
                    left.append(i * (q + 1) + j)
                    right.append(k * (q + 1) + l)
                    factors.append(a * comb(q, j) * comb(q, l) / comb(2 * q, v))
    return tuple(map(np.asarray, (left, right, rows, factors)))


def tangent_net(h, axis):
    """Coefficients of W² times a rational partial in unit cell coordinates."""
    if axis:
        return tangent_net(h.swapaxes(0, 1), 0).swapaxes(0, 1)
    p, q = np.subtract(h.shape[:2], 1)
    i, k, rows, factors = _pairs(int(p), int(q))
    data = h.reshape(-1, 4)
    a, b = data[i], data[k]
    chords = a[:, :3] * b[:, 3:] - b[:, :3] * a[:, 3:]
    terms = chords * factors[:, None]
    return np.column_stack([np.bincount(rows, w) for w in terms.T]).reshape(2 * p - 1, 2 * q + 1, 3)


def generators(h, axis):
    """Bound nonzero directions while requiring motion on each boundary line."""
    if axis:
        return generators(h.swapaxes(0, 1), 0)
    p, q = h.shape[:2]
    if p > 10 or q > 10 or p < 2 or q < 1 or np.min(h[..., 3]) <= 0:
        return None
    # Common positive scalings do not affect the directions. Work near
    # the local origin even when the controls carry a large translation.
    scale = np.max(abs(h[..., :3]))
    if not scale or not np.isfinite(scale):
        return None
    scaled = h / np.array([scale, scale, scale, np.max(h[..., 3])])
    net = tangent_net(scaled, 0)
    lengths = np.hypot.reduce(net, axis=2)
    live = lengths > 0
    if not live[:, 0].any() or not live[:, -1].any():
        return None
    if not live.all():
        # A floating-point cancellation is not evidence of a structural
        # zero. Require identical homogeneous rows in every contributing pair.
        i, j, rows, _ = _pairs(p - 1, q - 1)
        check = np.logical_not(live.ravel()[rows])
        flat = h.reshape(-1, 4)
        if np.any(flat[i[check]] != flat[j[check]]):
            return None
    size = lengths[live, None]
    error = 2048 * np.finfo(float).eps * p
    if np.any(size <= error):
        return None
    rays = net[live] / size
    margin = error / size
    return rays - margin, rays + margin


def radial(h, u, v):
    """Direction boxes for chords from one corner to every other site."""
    from ._bounds import Bounds

    if np.min(h[..., 3]) <= 0:
        return None
    data = h[:: (-1 if u else 1), :: (-1 if v else 1)]
    origin = data[0, 0]
    same = (data == origin).all(axis=2)
    # Positive interior basis weights and three live opposite corners
    # force a nonzero combination away from the common corner.
    if same[0, -1] or same[-1, 0] or same[-1, -1]:
        return None
    x = data[np.logical_not(same)]
    scale = np.max(data[..., 3])
    size = np.max(abs(data[..., :3]))
    if not size or not np.isfinite(size):
        return None
    a = (x[:, :3] / size) * (origin[3] / scale)
    b = (origin[:3] / size) * (x[:, 3:] / scale)
    rays = a - b
    d = np.hypot.reduce(rays, axis=1)[:, None]
    pad = 2048 * np.finfo(float).eps
    if np.any(d <= pad):
        return None
    return Bounds((rays - pad) / d, (rays + pad) / d)


def profile_row(a, b, reverse, sharp, degree):
    """Bernstein coefficients on one clipped profile span in chart order."""
    from ._corner import elevation
    from ._detail import _PROFILE
    from ._mesh_bounds import _restriction

    if not 0 <= a < b <= 1:
        return None
    if sharp:
        row = np.array([1.0, 0.0, 0.0, 0.0])
    else:
        k = int(4 * a)
        a, b = 4 * a - k, 4 * b - k
        if b > 1:
            return None
        row = _PROFILE[k]
    values = _restriction(3, a, b) @ row
    if degree != 3:
        values = elevation(3, degree) @ values
    return values[::-1] if reverse else values


def profile_factors(cell, details, shape):
    """Scalar Bernstein factors and homogeneous displacements on one span.

    A constant core contributes a scalar one. An empty list means that
    no profile contributes and None means the span is not polynomial.
    """
    if not details:
        return []
    changes, _, cosine, _ = details
    factors = []
    for window, level, delta in changes:
        if cosine is not None and window.sharp_axis is None:
            return None
        spans = [
            sorted((x - window.anchor[i]) * window.scales[i] * (4.0**level) for x in cell.span(i))
            for i in (0, 1)
        ]
        if any(a >= 1 for a, b in spans):
            continue
        if window.sharp_axis is None and all(0 <= a < b <= 0.25 for a, b in spans):
            factors.append((1.0, delta))
            continue
        rows = [
            profile_row(a, b, window.scales[i] < 0, window.sharp_axis == i, shape[i] - 1)
            for i, (a, b) in enumerate(spans)
        ]
        if any(r is None for r in rows):
            return None
        factors.append((np.outer(*rows)[..., None], delta))
    return factors


def polynomial(net, cell, details):
    """Recover the exact homogeneous net on a single polynomial span of every detail."""
    factors = profile_factors(cell, details, net.shape)
    if factors is None:
        return None
    for coefficient, delta in factors:
        net = net + coefficient * delta
    return net


def profile_cells(root, *contexts):
    """Reusable snapshot of the common profile spans for normal queries."""
    return tuple(iter_profile_cells(root, *contexts))


def iter_profile_cells(root, *contexts):
    """Emit spans lazily so a small motion budget need not build the full grid."""
    from ._lr import Cell

    # During a drag either field can contribute a unique transition.
    profiles = {(w, level) for ctx in contexts if ctx for w, level, _ in ctx[0]}
    if not profiles:
        yield root
        return
    cuts = [set(root.span(axis)) for axis in (0, 1)]
    for window, level in profiles:
        intervals = []
        for axis in (0, 1):
            anchor = window.anchor[axis]
            radius = 4.0 ** (-level) / window.scales[axis]
            lo, hi = root.span(axis)
            start, end = sorted((anchor, anchor + radius))
            if start >= hi or end <= lo:
                break
            n = 1 if axis == window.sharp_axis else 4
            intervals.append([anchor + radius * (i / n) for i in range(n + 1)])
        else:
            for axis, points in enumerate(intervals):
                lo, hi = root.span(axis)
                cuts[axis].update(t for t in points if lo < t < hi)
    x, y = map(sorted, cuts)
    for a, b in pairwise(x):
        for c, d in pairwise(y):
            yield Cell(a, b, c, d)


def corner_polynomial(base, cell, corner, details):
    """Homogeneous cubic in a translated frame outside the central LR square.

    Subtract the repeated corner *before* restricting. The leading
    quadratic and cubic terms then survive even on very small cells.
    Keep large constant profile terms in the reference value only.
    """
    from ._lr import Cell
    from ._mesh_bounds import _contains, pole_subnet

    u, v = corner
    if base.shape != (4, 4, 4) or not any(
        (hi <= 0.25 if not s else lo >= 0.75)
        for s, (lo, hi) in zip(corner, (cell.span(0), cell.span(1)), strict=True)
    ):
        return None
    factors = profile_factors(cell, details, base.shape)
    if factors is None:
        return None
    root = Cell(u * 0.5, u * 0.5 + 0.5, v * 0.5, v * 0.5 + 0.5)
    if not _contains(root, cell):
        return None
    anchor = base[-u, -v].copy()
    diff = pole_subnet(base - anchor, root, cell)
    for coefficient, delta in factors:
        origin = coefficient if np.isscalar(coefficient) else coefficient[-u, -v]
        anchor += origin * delta
        if not np.isscalar(coefficient):
            diff += (coefficient - origin) * delta
    if not anchor[3] > 0:
        return None
    diff[..., :3] -= (diff[..., 3:] / anchor[3]) * anchor[:3]
    diff[..., 3] += anchor[3]
    return diff
