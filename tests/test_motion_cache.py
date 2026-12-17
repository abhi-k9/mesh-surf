"""Bounded reuse of the last motion preview."""

import unittest

from mesh_surf import MotionIndex

if __package__:
    from .test_drag_index import grid
else:
    from test_drag_index import grid


class Checks(unittest.TestCase):
    def test_eviction(self):
        from mesh_surf._motion_coefficients import CoefficientCache

        c = CoefficientCache(2)
        c.record("x", None)
        c.record("y", (2,))
        self.assertEqual(c.find("x"), (True, None))
        c.record("z", (3,))
        self.assertEqual(c.find("y"), (False, None))
        self.assertEqual(c.find("z"), (True, (3,)))
        self.assertEqual(c.hits, 2)
        c.clear()
        self.assertEqual(c.hits, 0)
        self.assertFalse(c.results)

    def test_capacity(self):
        s = grid()
        for x in (-1, 1.4):
            with self.assertRaisesRegex(ValueError, "coefficient_capacity"):
                MotionIndex(s, coefficient_capacity=x)
        c = MotionIndex(s, coefficient_capacity=0)
        self.assertEqual((c.coefficient_hits, c.coefficient_count), (0, 0))
