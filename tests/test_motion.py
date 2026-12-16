"""Continuity, orientation and conditioning during a proposed control drag."""

import unittest
from unittest.mock import patch

import numpy as np

from mesh_surf import RefinementError, SplinePanel, plan_point_move, plan_point_moves
from mesh_surf._bounds import Bounds
from mesh_surf._cell_bounds import native_cells
from mesh_surf._motion_bounds import swept

if __package__:
    from .test_spline_mesh import mixed
else:
    from test_spline_mesh import mixed


def square():
    return SplinePanel([[[i, j, 0] for j in range(2)] for i in range(2)], degree=1)


class MotionTests(unittest.TestCase):
    def test_preview_frame_isolated(self):
        for s, prefix in [(mixed(corner_rule="g2"), (4,)), (square(), ())]:
            ids = None
            if prefix:
                ids = s.insert_segment(4, "u", 0.53125, 0.375, 0.625, continuity=0).created
            args = (*prefix, np.linspace(0, 1, 33), 0.5)
            old = s.frame(*args, side="-+")
            p = plan_point_move(
                s, (*prefix, 0.53125, 0.5), [0, 0, 0.02], relative=True, controls=ids
            )
            future = p.frame(*args, side="-+")
            for a, b in zip(s.frame(*args, side="-+"), old):
                np.testing.assert_array_equal(a, b)
            self.assertGreater(abs(future.normal - old.normal).max(), 0.001)
            p.apply()
            for a, b in zip(s.frame(*args, side="-+"), future):
                np.testing.assert_allclose(a, b, atol=1e-14)
            with self.assertRaisesRegex(ValueError, "stale"):
                p.frame(*args)

    def test_normal_rotation(self):
        for dz in [1e-12, 0.5, 1e6]:
            s = square()
            p = plan_point_move(s, (1, 1), [0, 0, dz], relative=True)
            x = np.linspace(0, 1, 11)
            np.testing.assert_allclose(p.normal_rotation(x, 0), np.arctan(dz * x), rtol=1e-13)
        p = plan_point_move(s, (1, 1), [-2, 0, 0], relative=True)
        self.assertAlmostEqual(p.normal_rotation(1, 1), np.pi)
        with self.assertRaisesRegex(ValueError, "singular"):
            p.normal_rotation(1, 0.5)

    def test_recovered_orientation_hides_collapse(self):
        s = square()
        sites = [(i, j) for i in range(2) for j in range(2)]
        p = plan_point_moves(s, sites, [[-i, -j, 0] for i, j in sites])
        self.assertEqual(p.normal_rotation(0.5, 0.5), 0)
        r = p.fold_sample(np.linspace(0, 1, 6), 0.3)
        np.testing.assert_allclose(r.ratio, 0, atol=1e-14)
        np.testing.assert_allclose(r.fraction, 0.5)
        q = plan_point_move(s, (1, 1), [-2, 0, 0], relative=True)
        self.assertEqual(q.fold_sample(1, 1), (-1, 1))
        self.assertEqual(q.fold_sample(0, 0), (1, 0))

    def test_support(self):
        s = SplinePanel([[[i, j, 0] for j in range(6)] for i in range(6)], degree=1)
        p = plan_point_move(s, (0, 0), [0, 0, 0.1])
        self.assertEqual(p.affected_windows(), ((None, s.cells[0]),))
        self.assertEqual(plan_point_move(s, (0, 0), [0, 0, 0]).affected_windows(), ())
        s = mixed()
        i = s.insert_edge_point(1, 2)
        p = plan_point_move(s, (1, 1, 0), [0, 0, 0.01], relative=True, controls=[i])
        charts = {w.chart for w in p.affected_windows()}
        self.assertEqual(charts, set(s.control_charts(i)))
        self.assertTrue({1, 4} <= charts)

    def test_compact_windows_do_not_include_chart_poles(self):
        s = mixed()
        ids = s.insert_segment(4, "u", 0.47).created
        p = plan_point_move(s, (4, 0.48, 0.53), [0, 0, 0.1], controls=ids, relative=True)
        boxes = p.affected_windows()
        self.assertTrue(boxes)
        self.assertEqual(len(set(boxes)), len(boxes))
        for chart, (a, b, c, d) in boxes:
            self.assertEqual(chart, 4)
            self.assertTrue(0.25 <= a < b <= 0.75 and 0.25 <= c < d <= 0.75)
        q = plan_point_move(s, (4, 0.48, 0.53), [0, 0, 0.1], relative=True)
        self.assertEqual(sum(w.chart == 4 for w in q.affected_windows()), 4)

    def test_displacement_derivatives(self):
        s = mixed(corner_rule="regular")
        ids = s.insert_segment(4, "u", 0.47, continuity=0).created
        h = s.insert_edge_point(1, 2)
        s.set_weight(h, 1.4)
        s.set_weight(ids[3], 1.6)
        p = plan_point_move(s, (4, 0.47, 0.5), [0, 0, 0.05], relative=True)
        args = (4, np.linspace(0, 1, 30), 0.47)
        old = s.derivatives(*args)
        delta = p.offset_derivatives(*args)
        p.apply()
        for a, b, c in zip(s.derivatives(*args), old, delta):
            np.testing.assert_allclose(a - b, c, atol=3e-12)

    def test_swept_tangent_bounds(self):
        def box(v):
            a = np.array([v], float)
            return Bounds(a, a)

        x = box([1, 0, 0])
        y = box([0, 1, 0])
        zero = box([0, 0, 0])
        ratio, angle = swept(x, y, zero, box([0, 0, 0.2]))
        self.assertAlmostEqual(ratio[0], 1)
        self.assertAlmostEqual(angle[0], np.arctan(0.2))
        ratio, angle = swept(x, y, -x * 2, -y * 2)
        self.assertLessEqual(ratio[0], 0)
        self.assertTrue(np.isinf(angle[0]))

    def test_native_motion_check(self):
        s = square()
        p = plan_point_move(s, (1, 1), [0, 0, 0.1], relative=True)
        r = p.check_motion()
        self.assertTrue(r.clear)
        self.assertEqual(r.boxes_checked, 1)
        self.assertAlmostEqual(r.area_lower, 1)
        self.assertAlmostEqual(r.angle_upper, np.arctan(np.sqrt(2) * 0.1))
        p = plan_point_move(s, (1, 1), [-1.5, 0, 0], relative=True)
        self.assertFalse(p.check_motion().clear)
        s = mixed()
        ids = s.insert_segment(4, "u", 0.47).created
        p = plan_point_move(s, (4, 0.5, 0.5), [0, 0, 0.0001], controls=ids, relative=True)
        self.assertTrue(p.check_motion().clear)

    def test_motion_limits(self):
        s = square()
        p = plan_point_move(s, (1, 1), [-0.3, 0, 0.05], relative=True)
        self.assertTrue(p.check_motion(max_angle=0.2, min_area_ratio=0.65).clear)
        self.assertFalse(p.check_motion(max_angle=0.04).clear)
        self.assertFalse(p.check_motion(min_area_ratio=0.75).clear)
        for kw in (
            {"max_angle": -1},
            {"min_area_ratio": 1},
            {"max_angle": np.nan},
            {"max_angle": 2},
        ):
            with self.assertRaises(ValueError):
                p.check_motion(**kw)

    def test_isolate_issue(self):
        s = SplinePanel([[[i, j, 0] for j in range(3)] for i in range(3)], degree=1)
        p = plan_point_move(s, (0, 0), [0, 0, 0.4], relative=True)
        self.assertEqual(p.check_motion().issues, ())
        r = p.check_motion(max_angle=0.1)
        (issue,) = r.issues
        self.assertIsNone(issue.chart)
        self.assertEqual(issue.bounds, s.cells[0])
        self.assertEqual(issue.angle_upper, r.angle_upper)
        self.assertGreater(issue.area_lower, 0.9)

    def test_adaptive_limits(self):
        s = square()
        p = plan_point_move(s, (1, 1), [0, 0, 0.2], relative=True)
        r = p.check_motion(max_angle=0.15, max_depth=3, max_boxes=8)
        self.assertTrue(r.budget_exhausted)
        self.assertEqual(r.boxes_checked, 5)
        self.assertFalse(r.clear)
        q = p.check_motion(max_angle=0.15, max_depth=3)
        self.assertFalse(q.budget_exhausted)
        self.assertLess(q.boxes_checked, 85)
        self.assertGreater(q.boxes_checked, 5)
        self.assertLessEqual(q.angle_upper, r.angle_upper)
        with self.assertRaisesRegex(ValueError, "max_boxes"):
            p.check_motion(max_boxes=0)

    def test_quarter_turn_compresses_without_reversing(self):
        s = square()
        sites = [(i, j) for i in range(2) for j in range(2)]
        p = plan_point_moves(s, sites, [[-j, i, 0] for i, j in sites])
        r = p.check_motion(min_area_ratio=0.49)
        self.assertTrue(r.clear)
        self.assertAlmostEqual(r.area_lower, 0.5)
        self.assertAlmostEqual(r.angle_upper, 0)
        self.assertFalse(p.check_motion(min_area_ratio=0.51).clear)

    def test_witnesses_are_reproducible(self):
        s = square()
        p = plan_point_move(s, (1, 1), [-1.5, 0, 0], relative=True)
        self.assertIsNone(p.check_motion(max_probes=1).witness)
        w = p.check_motion(max_probes=5).witness
        self.assertEqual(w.reason, "area")
        self.assertEqual(w.value, p.fold_sample(*w.uv, side=w.side).ratio)
        q = plan_point_move(s, (1, 1), [0, 0, 1], relative=True)
        w = q.check_motion(max_angle=0.1, max_probes=5).witness
        self.assertEqual(w.reason, "angle")
        self.assertAlmostEqual(w.value, q.normal_rotation(*w.uv, side=w.side))

    def test_guards_are_bound_to_the_checked_plan(self):
        s = square()
        a = plan_point_move(s, (1, 1), [0, 0, 0.1], relative=True)
        b = plan_point_move(s, (1, 1), [-2, 0, 0], relative=True)
        good = a.check_motion()
        with self.assertRaisesRegex(ValueError, "preview"):
            b.apply(guard=good)
        with self.assertRaisesRegex(RefinementError, "motion"):
            b.apply(guard=b.check_motion())
        self.assertTrue(good.covers(a))
        a.apply(guard=good)
        self.assertFalse(good.covers(a))
        self.assertTrue(b.stale)

    def test_partial_preview(self):
        s = square()
        request = np.array([[-1.5, 0, 0], [0, 0, 0]])
        p = plan_point_moves(s, [(1, 1), (0, 0)], request, relative=True)
        request[:] = 42
        self.assertIs(p.scaled(1), p)
        self.assertEqual(p.scaled(0).motions, ())
        for t in (-1, 2, np.nan):
            with self.assertRaisesRegex(ValueError, "fraction"):
                p.scaled(t)
        q = p.scaled(0.5)
        self.assertLess(q.residual, 1e-14)
        self.assertFalse(p.check_motion().clear)
        q.apply(guard=q.check_motion())
        np.testing.assert_allclose(s.point(1, 1), [0.25, 1, 0])
        with self.assertRaisesRegex(ValueError, "stale"):
            p.scaled(0.2)

    def test_limit_motion(self):
        s = square()
        p = plan_point_move(s, (1, 1), [-2, 0, 0], relative=True)
        r = p.limit_motion(steps=10, min_area_ratio=0.25)
        self.assertLess(r.fraction, 0.375)
        self.assertGreaterEqual(r.rejected_fraction, 0.375)
        self.assertEqual(r.trials, 11)
        self.assertEqual(r.boxes_checked, 11)
        self.assertEqual(p.scaled(0.1).limit_motion().trials, 1)
        self.assertEqual(p.limit_motion(steps=0).fraction, 0)
        r.apply()
        self.assertGreater(s.point(1, 1)[0], 0.25)

    def test_total_search_budget(self):
        p = plan_point_move(square(), (1, 1), [-1.5, 0, 0], relative=True)
        r = p.limit_motion(steps=15, total_boxes=2)
        self.assertTrue(r.budget_exhausted)
        self.assertEqual(r.boxes_checked, 2)
        self.assertEqual(r.fraction, 0.5)
        self.assertTrue(r.check.clear)
        with self.assertRaisesRegex(ValueError, "total_boxes"):
            p.limit_motion(total_boxes=0)

    def test_search_reuses_only_unchanged_nets(self):
        s = square()
        p = plan_point_move(s, (1, 1), [-2, 0, 0], relative=True)
        with patch("mesh_surf._motion_bounds.native_cells", wraps=native_cells) as calls:
            r = p.limit_motion(steps=5)
        self.assertEqual(sum(c.args[0] is s for c in calls.call_args_list), 1)
        self.assertEqual(calls.call_count, 1 + r.trials)
        self.assertEqual(r.check, r.move.check_motion())

    def test_turn_peaks_between_endpoints(self):
        s = square()
        sites = [(i, j) for i in range(2) for j in range(2)]
        p = plan_point_moves(s, sites, [[-i - j, i - j, i] for i, j in sites])
        self.assertLess(p.normal_rotation(0.5, 0.5), 0.7)
        self.assertGreater(p.fold_sample(0.5, 0.5).ratio, 0)
        w = p.check_motion(max_angle=0.7, max_probes=1).witness
        self.assertEqual(w.reason, "angle")
        self.assertAlmostEqual(w.fraction, 0.5)
        self.assertAlmostEqual(w.value, np.pi / 4)

    def test_time_cone_follows_changing_projection(self):
        s = square()
        sites = [(i, j) for i in range(2) for j in range(2)]
        p = plan_point_moves(s, sites, [[-i - j, i - j, i] for i, j in sites])
        r = p.check_motion(max_angle=0.81)
        self.assertTrue(r.clear)
        self.assertGreaterEqual(r.angle_upper, np.pi / 4)
        self.assertEqual(r.boxes_checked, 1)
