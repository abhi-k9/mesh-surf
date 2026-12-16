"""Bounds and contact checks along a straight cage drag."""

import unittest

import numpy as np

from mesh_surf import plan_control_moves

if __package__:
    from .test_motion import square
    from .test_spline_mesh import mixed
else:
    from test_motion import square
    from test_spline_mesh import mixed


class SweepTests(unittest.TestCase):
    def test_world_bounds(self):
        s = square()
        p = plan_control_moves(s, {0: [0, 0, 3]}, relative=True)
        (box,) = p.swept_bounds()
        np.testing.assert_allclose(box.lower, [0, 0, 0], atol=1e-12)
        np.testing.assert_allclose(box.upper, [1, 1, 3])
        p.apply()
        with self.assertRaisesRegex(ValueError, "stale"):
            p.swept_bounds()

    def test_nested_weighted_activation(self):
        s = mixed()
        for _ in range(3):
            h = s.insert_edge_point(1, 2)
        p = plan_control_moves(s, {h: [0, 0, 2]}, relative=True)
        boxes = p.swept_bounds()
        self.assertGreater(len(boxes), 28)
        for b in boxes:
            a, c, d, e = b.bounds
            args = (b.chart, (a + c) / 2, (d + e) / 2)
            point = s.point(*args) + 0.73 * p.offset_at(*args)
            self.assertTrue(np.all(point >= b.lower) and np.all(point <= b.upper))
