"""Length checks around collapsed chart corners."""

import unittest

if __package__:
    from .test_pole import cage, shift
else:
    from test_pole import cage, shift


class Checks(unittest.TestCase):
    def test_rigid(self):
        s = cage()
        m = shift(s)
        opts = {"min_stretch": 0.9999, "max_stretch": 1.0001, "tighten": True}
        self.assertFalse(m.check_motion(**opts).clear)
        r = m.check_motion(**opts, allow_poles=True, keep_regions=True)
        self.assertTrue(r.clear)
        self.assertAlmostEqual(r.stretch_upper, 1, places=6)
        self.assertAlmostEqual(r.stretch_lower, 1, places=6)
        self.assertTrue(r.regions_at(4, 1, 1))
