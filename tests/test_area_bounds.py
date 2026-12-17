"""Area magnification over a drag."""

import unittest

import numpy as np

if __package__:
    pass
else:
    pass


class Checks(unittest.TestCase):
    def test_hull(self):
        from mesh_surf._bounds import Bounds
        from mesh_surf._motion_bounds import swept

        u, v, w = [Bounds(x[None], x[None]) for x in np.eye(3)]
        a, b, g = swept(u, v, w, w, expansion=True)
        self.assertGreaterEqual(g[0], np.sqrt(3))
        self.assertAlmostEqual(g[0], np.sqrt(3))
        self.assertAlmostEqual(a[0], 1)
        self.assertAlmostEqual(b[0], np.arctan(np.sqrt(2)))
