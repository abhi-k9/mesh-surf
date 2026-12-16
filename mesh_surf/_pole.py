"""Bernstein tangent generators for injectivity near collapsed corner frames."""

from functools import lru_cache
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
