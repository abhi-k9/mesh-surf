"""Connected chart continuity editing and local transfer checks."""

import unittest

import numpy as np

if __package__:
    from .test_spline_mesh import cube, mixed
else:
    from test_spline_mesh import cube, mixed


class ChartEditTests(unittest.TestCase):
    def test_preview_then_apply(self):
        s = mixed()
        uv = np.linspace(0.25, 0.75, 17)
        before = s.point(4, uv, 0.5)
        keys = set(s.control_points)
        plan = s.plan_segment(4, "u", 0.53125, 0.375, 0.625)
        self.assertEqual(len(plan.created), 26)
        self.assertEqual(plan.actual.multiplicity, 1)
        self.assertEqual(set(s.control_points), keys)
        self.assertFalse(plan.stale)
        self.assertEqual(plan.apply().created, plan.created)
        np.testing.assert_allclose(s.point(4, uv, 0.5), before, atol=1e-13)
        self.assertTrue(plan.stale)
        with self.assertRaisesRegex(ValueError, "stale"):
            plan.apply()

    def test_intervening_move_and_noop(self):
        s = cube()
        plan = s.plan_segment(0, "v", 0.45)
        s.set_weight(0, 1.2)
        with self.assertRaisesRegex(ValueError, "stale"):
            plan.apply()
        s.insert_segment(0, "v", 0.45)
        noop = s.plan_segment(0, "v", 0.45)
        self.assertEqual(noop.apply(), ((), ()))
        self.assertFalse(noop.stale)

    def test_inspect_flat_chart(self):
        s = mixed()
        self.assertEqual(s.chart_segments(4), ())
        plan = s.plan_segment(4, "v", 0.53125, 0.375, 0.625, continuity=0)
        plan.apply()
        self.assertIn(plan.actual, s.chart_segments(4))
        knots = s.chart_knots(4)
        self.assertEqual(set(knots), set(plan.created))
        self.assertTrue(all(len(u) == len(v) == 5 for u, v in knots.values()))
        knots.clear()
        self.assertGreater(len(s.chart_knots(4)), 0)
        self.assertEqual(s.chart_knots(3), {})
        with self.assertRaisesRegex(ValueError, "chart"):
            s.chart_segments(8)

    def test_cursor_insertion(self):
        for axis in ("u", "v"):
            s = mixed()
            site = (4, 0.53125, 0.53125)
            old = s.point(*site)
            p = s.plan_insertion(*site, axis=axis)
            self.assertEqual(p.actual.end - p.actual.start, 0.25)
            self.assertLess(p.requested.end - p.requested.start, 0.25)
            p.apply()
            np.testing.assert_allclose(s.point(*site), old, atol=1e-13)
            self.assertGreater(max(s.basis(*site).get(k, 0) for k in p.created), 0)
            with self.assertRaisesRegex(ValueError, "knot"):
                s.plan_insertion(*site, axis=axis)
        with self.assertRaisesRegex(ValueError, "cursor"):
            s.plan_insertion(0, 0.25, 0.5)
