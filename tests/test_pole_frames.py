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
