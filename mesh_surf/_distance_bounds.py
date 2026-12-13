"""Numerical lower distance bounds for a retained subset of a spline cell."""

from functools import lru_cache
from math import comb

import numpy as np

from ._closest_step import length
from ._nearest import _bounds as chord_bounds

_PAD = 512 * np.finfo(float).eps


@lru_cache(maxsize=64)
def _products(n, m):
    """Group Bernstein product factors by the output tensor index."""

    def axis(size):
        degree = size - 1
        i = np.arange(size)
        k = i[:, None] + i
        binom = np.array([comb(degree, j) for j in i], dtype=float)
        denominator = np.array([comb(2 * degree, j) for j in range(2 * degree + 1)], dtype=float)
        return k, np.outer(binom, binom) / denominator[k]

    i, x = axis(n)
    j, y = axis(m)
    key = (i[:, None, :, None] * (2 * m - 1) + j[None, :, None, :]).ravel()
    order = np.argsort(key, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(key[order])) + 1]
    return order, starts, np.kron(x, y).ravel()[order]


def _squared(nets, origins, points):
    """Minimum Bernstein coefficient ratio for ||X - p W||² / W².

    The denominator coefficients must all be positive. Center and scale
    before taking products. Relax each dot product by its own error scale.
    """
    size, n, m, _ = nets.shape
    if n * m > 36:
        # Avoid quadratic temporary storage on high degree charts.
        return np.zeros(size)
    order, starts, factors = _products(n, m)
    h = nets.reshape(size, n * m, 4)
    w = h[:, :, 3]
    good = (w > 0).all(axis=1)
    scale = w.max(axis=1)
    d = (h[:, :, :3] - (points - origins)[:, None] * w[:, :, None]) / scale[:, None, None]
    w = w / scale[:, None]
    factor = abs(d).max(axis=(1, 2))
    d = d / np.where(factor > 0, factor, 1)[:, None, None]

    def coefficients(values):
        return np.add.reduceat(values.reshape(size, -1)[:, order] * factors, starts, axis=1)

    weights = coefficients(w[:, :, None] * w[:, None, :])

    def minimum(vectors):
        mag = abs(vectors)
        product = vectors @ vectors.transpose(0, 2, 1) - _PAD * (mag @ mag.transpose(0, 2, 1))
        return (coefficients(product) / weights).min(axis=1)

    ratio = minimum(d)
    # On ruled patches a free axial coordinate can make every coefficient
    # bound too loose. Dropping that component is a valid relaxation even
    # if the rulings are neither parallel nor perpendicular to a section.
    if n == 2 or m == 2:
        j = m if n == 2 else 1
        axis = h[:, j, :3] / w[:, j, None] - h[:, 0, :3] / w[:, 0, None]
        norm = length(axis)
        axis = axis / np.where(norm > 0, norm, 1.0)[:, None]
        axial = np.einsum("ijk,ik->ij", d, axis)
        projected = minimum(d - axial[:, :, None] * axis[:, None, :])
        ratio = np.maximum(ratio, np.where(np.isfinite(projected), projected, 0.0))
    result = factor * np.sqrt(np.maximum(0, ratio))
    return np.where(
        good & (weights.min(axis=1) > np.finfo(float).tiny) & np.isfinite(result), result, 0.0
    )


def _chords(triangles, xyz, points, owners, widths):
    """Enclose each curved triangle by expanding its vertex interpolant.

    Subtract the midpoint of each derivative interval. In the barycentric
    average the affine part cancels. Mean absolute displacement from a
    coordinate's mean is at most half its range, giving the factor 1/4.
    """
    spans = np.ptp(triangles, axis=1)
    error = np.einsum("ij,ijk->ik", spans, widths[owners]) * 0.25
    lower, _ = chord_bounds(xyz, points[owners])
    values = lower - length(error)
    result = np.full(len(points), np.inf)
    np.minimum.at(result, owners, np.where(np.isfinite(values), values, 0.0))
    return np.where(np.isfinite(result), result, 0.0)


def upper_bounds(points, distance, scale):
    """Outward allowance for a rounded feasible point and its norm."""
    magnitude = np.maximum(np.maximum(abs(points).max(axis=1), distance), scale)
    return np.nextafter(distance + _PAD * magnitude, np.inf)


def _support(pieces, points, directions):
    """Project every coefficient box along a candidate separating direction."""
    n = directions
    scale = abs(n).max(axis=1)
    n = n / np.where(scale > 0, scale, 1.0)[:, None]
    norm = length(n)
    n = n / np.where(norm > 0, norm, 1.0)[:, None]
    lo = np.array([s.lo for s in pieces])
    hi = np.array([s.hi for s in pieces])
    extreme = np.where(n[:, None, :] >= 0, lo, hi)
    return np.einsum("ijk,ik->ij", extreme - points[:, None, :], n).min(axis=1)


def lower_bounds(pieces, points, directions, triangles, xyz, owners):
    """One lower bound per cell/query pair. owners maps triangles to pairs."""
    lo = np.array([s.lower for s in pieces])
    hi = np.array([s.upper for s in pieces])
    widths = np.array([s.widths for s in pieces])
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        lower = length(np.maximum(0, np.maximum(lo - points, points - hi)))
        lower = np.maximum(lower, _support(pieces, points, directions))
        lower = np.maximum(lower, _chords(triangles, xyz, points, owners, widths))
        # Every piece here belongs to the same native cell. An edited
        # nonpolynomial profile is absent from its base Bernstein net.
        if pieces[0].source.details is None:
            nets = np.stack([s.nets[0, 0] for s in pieces])
            lower = np.maximum(lower, _squared(nets, pieces[0].source.origin, points))
        magnitude = np.maximum(abs(lo), abs(hi)).max(axis=1)
        magnitude = np.maximum(magnitude, abs(points).max(axis=1))
        magnitude = np.maximum(magnitude, pieces[0].source.scale.max())
        padded = np.nextafter(lower - _PAD * magnitude, -np.inf)
    return np.where(np.isfinite(padded), np.maximum(0, padded), 0.0)
