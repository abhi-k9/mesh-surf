"""Actionable motion reports."""

import unittest

if __package__:
    from .test_drag_index import drag, grid, nested
else:
    from test_drag_index import drag, grid, nested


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

    def test_unexamined(self):
        m = drag(grid(), 7)
        r = m.check_motion(max_boxes=1)
        self.assertEqual(r.status, "unresolved")
        self.assertEqual(r.reasons(), ("unexamined",))
        for region in r.issues:
            self.assertEqual(r.reasons(region), ("unexamined",))
        r = m.check_motion(max_boxes=4, max_depth=1, min_depth=1)
        self.assertTrue(r.budget_exhausted)
        self.assertEqual(r.status, "clear")

    def test_counts(self):
        m = drag(grid(), 7)
        self.assertEqual(m.check_motion(max_boxes=1).issue_counts(), {"unexamined": 4})
        r = m.check_motion(max_angle=0.001, max_depth=1, max_stretch=1.0001)
        self.assertEqual(r.issue_counts()["angle"], len(r.issues))
        self.assertGreater(r.issue_counts()["stretch"], 0)
        self.assertIsNone(r.regions)
        self.assertFalse(m.check_motion().issue_counts())

    def test_replay(self):
        from mesh_surf import MotionWitness

        m = drag(grid(2))
        w = m.check_motion(max_angle=0.001, max_probes=5).witness
        self.assertAlmostEqual(m.scaled(w.fraction).normal_rotation(*w.site, side=w.side), w.value)
        self.assertEqual(MotionWitness(0, (0.5, 0.7), "++", 1, "angle", 2).site, (0, 0.5, 0.7))

    def test_lookup(self):
        r = drag(grid(), 7).check_motion(max_angle=0.001)
        self.assertEqual(r.issues_at(0.2, 0.2), r.issues)
        self.assertFalse(r.issues_at(1, 1))
        r = drag(nested(), 6).check_motion(max_boxes=1)
        self.assertTrue(r.issues_at(4, 1, 1))
        for bad in ((1, 1), (7, 1, 1), (4, 2, 2)):
            with self.assertRaises(ValueError):
                r.issues_at(*bad)

    def test_sides(self):
        from dataclasses import replace

        from mesh_surf import MotionWitness

        r = drag(grid(), 7).check_motion(max_angle=0.001)
        self.assertIsNone(r.witness_region)
        for side in ("++", "+-", "-+", "--"):
            w = MotionWitness(None, (0.2, 0.2), side, 1, "angle", 0.1)
            leaf = replace(r, witness=w).witness_region
            self.assertEqual(leaf.bounds.u0 == 0.2, side[0] == "+")
            self.assertEqual(leaf.bounds.v0 == 0.2, side[1] == "+")

    def test_probes(self):
        m = drag(grid(2))
        self.assertEqual(m.check_motion(max_probes=20).probes_checked, 0)
        r = m.check_motion(max_angle=0.001, max_probes=20)
        self.assertEqual(r.probes_checked, 1)
        self.assertIs(r.witness_region, r.issues[0])
        q = m.check_motion(max_angle=0.125, max_probes=1)
        self.assertEqual(q.probes_checked, 1)
        self.assertIsNone(q.witness)
