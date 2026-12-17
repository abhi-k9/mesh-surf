"""Bernstein control of tangent motion."""

import unittest

import numpy as np


class Checks(unittest.TestCase):
    def test_mask(self):
        from mesh_surf._pole_normals import _live

        for i, j in np.ndindex(2, 2):
            live = _live((11, 11), (i, j))[:: 1 - 2 * i, :: 1 - 2 * j]
            self.assertEqual(live.sum(), 116)
            self.assertTrue(live[1, 1] and live[0, 3] and live[3, 0])
            self.assertFalse(live[:3, 0].any() or live[0, :3].any())

    def test_perturb(self):
        from mesh_surf._pole_normals import _collapsed

        h = np.ones((4, 4, 4))
        h[2, 2, 3] = np.nextafter(1.0, 2.0)
        self.assertFalse(_collapsed(h, (1, 1)))
        self.assertTrue(_collapsed(h, (0, 0)))
