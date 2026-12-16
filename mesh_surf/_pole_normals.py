"""Homogeneous normal polynomials and their variation on cubic sectors."""

from functools import lru_cache
from math import comb

import numpy as np

from ._pole import tangent_net


@lru_cache(maxsize=16)
def _product(shape_a, shape_b):
    def axis(n, m):
        i, j = np.arange(n), np.arange(m)
        k = i[:, None] + j
        f = np.array([comb(n - 1, x) for x in i], float)
        g = np.array([comb(m - 1, y) for y in j], float)
        den = np.array([comb(n + m - 2, x) for x in range(n + m - 1)], float)
        return k, np.outer(f, g) / den[k]

    h, w = np.add(shape_a, shape_b) - 1
    u, a = axis(shape_a[0], shape_b[0])
    v, b = axis(shape_a[1], shape_b[1])
    rows = u[:, None, :, None] * w + v[None, :, None, :]
    scale = a[:, None, :, None] * b[None, :, None, :]
    return rows.ravel(), scale.reshape(-1, 1), (h, w, 3)


def cross_net(x, y):
    """Tensor Bernstein coefficients of the pointwise vector cross product."""
    rows, scale, shape = _product(x.shape[:2], y.shape[:2])
    vectors = np.cross(x.reshape(-1, 1, 3), y.reshape(1, -1, 3)).reshape(-1, 3)
    return np.column_stack([np.bincount(rows, z) for z in (vectors * scale).T]).reshape(shape)


def normal_net(h):
    """Oriented Jacobian multiplied by the positive factor W to the fourth."""
    return cross_net(tangent_net(h, 0), tangent_net(h, 1))
