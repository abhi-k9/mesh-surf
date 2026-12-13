"""Connected chart continuity editing and local transfer checks."""

import unittest

import numpy as np

from mesh_surf._chart_coarsen import fit_chart
from mesh_surf._lr import Line, RefinementError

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

    def test_inverse_insertion_recovers_edited_homogeneous_rows(self):
        s = mixed()
        ids = s.insert_segment(4, "u", 0.53125, 0.375, 0.625).created
        for i in ids:
            s.set_weight(i, 1 + i / 20)
            s.set_control_point(i, [1, 2, i / 10])
        expected = {k: s._values[i] for i, k in s.chart_knots(4).items()}
        s.insert_segment(4, "u", 0.53125, 0.375, 0.625, continuity=0)
        old = s._chart_basis(4)
        line = Line(0, 0.53125, 0.375, 0.625, 1)
        mesh, _ = old.layout.mesh.edit(line)
        basis, new = fit_chart(old, mesh, line, s._values, s._next)
        self.assertEqual(expected.keys(), basis.ids.keys())
        self.assertLess(len(new), len(ids))
        for key, i in basis.ids.items():
            np.testing.assert_allclose(new.get(i, s._values.get(i)), expected[key], atol=1e-13)
        line = Line(1, 0.5, 0.25, 0.75, 0)
        with self.assertRaisesRegex(RefinementError, "profile"):
            fit_chart(old, None, line, s._values, s._next)

    def test_smooth_and_reject_loss(self):
        s = mixed()
        args = (4, "u", 0.53125, 0.375, 0.625)
        s.insert_segment(*args, continuity=0)
        s.edit_segment(*args, continuity=1)
        h = max(s.chart_knots(4), key=lambda i: s.basis(4, 0.53125, 0.5).get(i, 0))
        s.set_weight(h, 1.7)
        s.set_control_point(h, [1, 1, 2])
        u, v = np.mgrid[0.25:0.75:33j, 0.25:0.75:33j]
        old = s.point(4, u, v)
        p = s.plan_segment(*args, continuity=2)
        self.assertGreater(p.deviation_bound, 0)
        # The unrestricted control hull alone gives a bound of 2.506.
        self.assertLess(p.deviation_bound, 2)
        with self.assertRaisesRegex(RefinementError, "tolerance"):
            p.apply()
        for tol in [-1, np.nan, np.inf]:
            with self.assertRaisesRegex(ValueError, "tolerance"):
                p.apply(tolerance=tol)
        self.assertFalse(p.stale)
        np.testing.assert_array_equal(s.point(4, u, v), old)
        p.apply(tolerance=p.deviation_bound)
        change = np.linalg.norm(old - s.point(4, u, v), axis=2).max()
        self.assertGreater(change, 0)
        self.assertLessEqual(change, p.deviation_bound)

    def test_remove_added_knot_and_preserve_backbone(self):
        s = cube(corner_rule="g2")
        line = (0, "v", 0.47, 0.375, 0.625)
        with self.assertRaises(RefinementError):
            s.edit_segment(*line, continuity=3)
        s.insert_segment(0, "u", 0.5)
        t = np.linspace(0, 1, 47)
        h = max(s.chart_knots(0), key=lambda i: s.basis(0, 0.5, 0.5).get(i, 0))
        s.set_weight(h, 1.35)
        s.set_control_point(h, [1, 2, 3])
        old = s.frame(0, t, 0.5)
        s.insert_segment(*line, continuity=0)
        with self.assertRaises(RefinementError):
            s.insert_segment(*line, continuity=3)
        s.edit_segment(*line, continuity=3)
        self.assertEqual(len(s.chart_knots(0)), 25)
        for a, b in zip(old, s.frame(0, t, 0.5)):
            np.testing.assert_allclose(a, b, atol=5e-13)
        with self.assertRaisesRegex(RefinementError, "profile"):
            s.edit_segment(0, "u", 0.5, continuity=3)
        with self.assertRaises(RefinementError):
            s.edit_segment(*line, continuity=3)

    def test_collapse_then_reactivate(self):
        for factory, f in ((cube, 0), (mixed, 4)):
            s = factory()
            if factory is cube:
                h = s.insert_face_point(0)
                s.set_control_point(h, [0.4, 0.5, 0.7])
                s.set_weight(h, 1.3)
            with self.assertRaisesRegex(RefinementError, "active"):
                s.plan_chart_collapse(f)
            t = np.linspace(0, 1, 41)
            old = s.derivatives(f, t, t)
            s.insert_segment(f, "u", 0.45)
            s.insert_segment(f, "v", 0.55)
            plan = s.plan_chart_collapse(f)
            self.assertIsNone(plan.actual)
            self.assertEqual(set(plan.retired), set(s.chart_knots(f)))
            (center,) = plan.apply().created
            self.assertEqual(s.chart_knots(f), {})
            for a, b in zip(old, s.derivatives(f, t, t)):
                np.testing.assert_allclose(a, b, atol=3e-12)
            self.assertIn(center, s.basis(f, 0.5, 0.5))
            self.assertEqual(s.insert_segment(f, "u", 0.4).retired, (center,))
