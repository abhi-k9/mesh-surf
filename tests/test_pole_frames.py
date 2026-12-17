"""Directions on tiny cubic corner paths."""

import unittest

import numpy as np


class Checks(unittest.TestCase):
    def test_fractions(self):
        from mesh_surf._pole_frames import _fractions

        a, b = _fractions(
            np.array([1.0e-300, 0, 1.0e-300, 1.0e-300]),
            np.array([1.0e-150, 1.0e-300, 0.0, 2.0e-150]),
        )
        np.testing.assert_allclose(a, [0.5, 0, 1, 0.2])
        np.testing.assert_allclose(a + b, 1)

    def test_partial(self):
        from mesh_surf._bezier import bernstein, tensor_field
        from mesh_surf._pole_frames import _partial

        rng = np.random.default_rng(58)
        net = rng.normal(size=(3, 4, 4))
        net[0, :2] = 0
        x, y = rng.random((2, 24))
        expected = tensor_field(bernstein(x, 2), bernstein(y, 3), net) / (x + y * y)[:, None]
        np.testing.assert_allclose(_partial(net, x, y), expected, atol=1.0e-14)
