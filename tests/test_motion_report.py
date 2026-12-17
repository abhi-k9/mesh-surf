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
