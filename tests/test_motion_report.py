"""Actionable motion reports."""

import unittest

if __package__:
    from .test_drag_index import drag, grid
else:
    from test_drag_index import drag, grid


class Checks(unittest.TestCase):
    def test_status(self):
        m = drag(grid(2))
        self.assertEqual(m.check_motion().status, "clear")
        self.assertEqual(m.check_motion(max_angle=0.001).status, "unresolved")
        r = m.check_motion(max_angle=0.001, max_probes=5)
        self.assertEqual(r.status, "violation")
        self.assertEqual(r.witness.reason, "angle")

    def test_limits(self):
        r = drag(grid(2)).check_motion(
            max_angle=0.001, max_stretch=1.00001, max_area_ratio=1.00001, max_anisotropy=1.00001
        )
        self.assertEqual(r.reasons(), ("angle", "growth", "stretch", "anisotropy"))
        self.assertEqual(r.reasons(r.issues[0]), r.reasons())
        from dataclasses import replace

        equal = replace(
            r,
            area_lower=r.min_area_ratio,
            angle_upper=r.max_angle,
            area_upper=r.max_area_ratio,
            stretch_lower=r.min_stretch,
            stretch_upper=r.max_stretch,
            anisotropy_upper=r.max_anisotropy,
        )
        self.assertEqual(equal.reasons(), ("area",))
        self.assertTrue(replace(equal, area_lower=1.0).clear)
