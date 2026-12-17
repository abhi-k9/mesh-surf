"""Bounded reuse of the last motion preview."""

import unittest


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
