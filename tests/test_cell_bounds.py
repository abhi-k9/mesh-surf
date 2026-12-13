"""Algebraic tests for batched Bernstein restriction on clipped cell boxes."""

import unittest
from math import comb

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from mesh_surf._cell_bounds import _transforms
from mesh_surf._mesh_bounds import _restriction


def basis(p, x):
    return np.stack([comb(p, i) * x**i * (1 - x) ** (p - i) for i in range(p + 1)], axis=-1)


class RestrictionTests(unittest.TestCase):
    def test_restriction_reproduces_bernstein_basis_on_each_interval(self):
        # Check evaluation, not just agreement with the two-split algorithm.
        rng = np.random.default_rng(512)
        spans = np.sort(rng.uniform(size=(1024, 2)), axis=1)
        spans[:6] = [
            [0, 1],
            [0, 0.25],
            [0.75, 1],
            [0.5, 0.5],
            [0, np.finfo(float).tiny],
            [np.nextafter(1, 0), 1],
        ]
        t = np.array([0.0, 0.125, 0.5, 0.9, 1.0])
        sizes = {1, 2, 3, 4, 5, 6, 8, 13}
        for n in (1, 8, 9, 1024):
            a, b = spans[:n].T
            matrices = _transforms(sizes, spans[:n])
            self.assertEqual(matrices.keys(), sizes)
            x = (1 - t) * a[:, None] + t * b[:, None]
            for m, matrix in matrices.items():
                with self.subTest(n=n, size=m):
                    self.assertEqual(matrix.shape, (n, m, m))
                    self.assertTrue((matrix >= 0).all())
                    assert_allclose(matrix.sum(axis=2), 1, atol=3e-15, rtol=0)
                    assert_array_equal(matrix[0], np.eye(m))
                    assert_allclose(basis(m - 1, t) @ matrix, basis(m - 1, x), atol=4e-15, rtol=0)

    def test_partial_degree_sets_and_noncontiguous_spans(self):
        rng = np.random.default_rng(12)
        data = np.sort(rng.uniform(size=(65, 2, 2)), axis=2)
        # Real clipped rectangles interleave u and v. Repeated spans can
        # straddle the last short batch.
        data[-1] = data[0]
        copy = data.copy()
        for spans in (data[:, 0], data[::-1, 1]):
            for sizes in ({1}, {3, 4, 5}, {1, 6}, {7, 8, 9}):
                matrices = _transforms(sizes, spans)
                self.assertEqual(matrices.keys(), sizes)
                for size, matrix in matrices.items():
                    expected = np.stack([_restriction(size - 1, a, b) for a, b in spans])
                    assert_allclose(matrix, expected, atol=3e-15, rtol=0)
        assert_array_equal(data, copy)
