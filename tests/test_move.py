"""Direct manipulation tests in native chart and panel coordinates."""

import unittest
from unittest.mock import patch

import numpy as np

from mesh_surf import (
    PointEditor,
    RefinementError,
    SplinePanel,
    plan_point_move,
    plan_point_moves,
)

if __package__:
    from .test_spline_mesh import mixed
else:
    from test_spline_mesh import mixed


def panel():
    return SplinePanel(
        [[[i, j, 0] for j in range(4)] for i in range(4)],
        weights=np.linspace(1, 2, 16).reshape(4, 4),
    )


class MoveTests(unittest.TestCase):
    def test_minimum_norm(self):
        for s, site in [(panel(), (0.3, 0.8)), (mixed(corner_rule="g2"), (4, 0.4, 0.6))]:
            old = s.point(*site)
            weights = s.weights
            target = old + [0, 0.01, 0.02]
            plan = plan_point_move(s, site, target)
            self.assertFalse(plan.stale)
            np.testing.assert_array_equal(old, s.point(*site))
            b = s.basis(*site)
            factor = (target - old) / sum(x * x for x in b.values())
            for i, d in plan.motions:
                np.testing.assert_allclose(d, b[i] * factor, atol=1e-14)
            self.assertGreaterEqual(plan.deviation_bound, np.linalg.norm(target - old) - 1e-14)
            plan.apply()
            self.assertEqual(s.weights, weights)
            np.testing.assert_allclose(s.point(*site), target, atol=1e-14)
            with self.assertRaisesRegex(ValueError, "stale"):
                plan.apply()

    def test_local_controls_only(self):
        s = mixed()
        site = (4, 0.5, 0.5)
        ids = s.insert_segment(4, "u", 0.51).created
        old = s.point(1, 0.5, 0.5)
        target = s.point(*site) + [0, 0, 0.1]
        move = plan_point_move(s, site, target, controls=ids)
        self.assertTrue(set(move.apply()) <= set(ids))
        np.testing.assert_allclose(s.point(*site), target)
        np.testing.assert_array_equal(old, s.point(1, 0.5, 0.5))
        with self.assertRaisesRegex(RefinementError, "influences"):
            plan_point_move(s, (1, 0.5, 0.5), target, controls=ids)
        with self.assertRaisesRegex(ValueError, "target"):
            plan_point_move(s, site, [1, 2, np.nan])
        with self.assertRaises(ValueError):
            plan_point_move(s, site, target, controls=[-1])

    def test_sub_ulp_offset(self):
        offset = 2.0**45
        s = SplinePanel([[[offset + i, offset + j, offset] for j in range(4)] for i in range(4)])
        site = (0.4, 0.6)
        old = s.point(*site)
        d = [0, 0, 1e-5]
        np.testing.assert_array_equal(old, old + d)
        p = plan_point_move(s, site, d, relative=True)
        self.assertLess(p.residual, 1e-18)
        p.apply()
        self.assertAlmostEqual(s._evaluate(*site, "++", 0, local=True)[0][2], 1e-5, places=17)
        self.assertGreater(np.linalg.norm(s.normal(*site) - [0, 0, 1]), 1e-7)

    def test_impossible_coordinate_range(self):
        s = panel()
        with self.assertRaisesRegex(RefinementError, "range"):
            plan_point_move(s, (0.5, 0.5), [0, 0, 1e308], controls=[0], relative=True)
        self.assertEqual(s.point(0, 0)[2], 0)

    def test_pin_and_drag(self):
        s = panel()
        sites = [(0.3, 0.3), (0.4, 0.6), (0.76, 0.9)]
        old = np.array([s.point(*site) for site in sites])
        d = np.zeros_like(old)
        d[1, 2] = 0.2
        p = plan_point_moves(s, sites, d, relative=True)
        self.assertEqual(p.rank, 3)
        self.assertLess(p.residual, 1e-14)
        p.apply()
        np.testing.assert_allclose(
            np.array([s.point(*site) for site in sites]), old + d, atol=1e-14
        )

    def test_duplicate_seam_constraints(self):
        s = mixed()
        sites = [(1, 0.7, 0), (4, 0, 0.7)]
        d = [0.1, 0.02, 0]
        p = plan_point_moves(s, sites, [d, d], relative=True)
        self.assertEqual(p.rank, 1)
        with self.assertRaisesRegex(RefinementError, "incompatible"):
            plan_point_moves(s, sites, [d, [0, 0, 0]], relative=True)
        self.assertFalse(p.stale)
        old = s.point(*sites[0])
        p.apply()
        for site in sites:
            np.testing.assert_allclose(s.point(*site), old + d, atol=1e-14)

    def test_motion_and_resolution_guards(self):
        s = panel()
        site = (0.25, 0.25)
        old = s.point(*site)
        plan = plan_point_move(s, site, [0, 0, 0.01], controls=[15], relative=True)
        self.assertGreater(plan.deviation_bound, 1)
        with self.assertRaisesRegex(RefinementError, "max_motion"):
            plan.apply(max_motion=0.1)
        for value in [-1, np.inf, np.nan]:
            with self.assertRaisesRegex(ValueError, "max_residual"):
                plan.apply(max_residual=value)
        self.assertFalse(plan.stale)
        np.testing.assert_array_equal(s.point(*site), old)
        tiny = plan_point_move(s, (1, 1), [1e-24, 0, 0], relative=True)
        self.assertGreater(tiny.residual, 0)
        with self.assertRaisesRegex(RefinementError, "max_residual"):
            tiny.apply(max_residual=0)
        self.assertEqual(plan.apply(max_motion=plan.deviation_bound), (15,))

    def test_control_stiffness(self):
        s = panel()
        site = (0.5, 0.5)
        b = s.basis(*site)
        d = np.array([0, 0, 0.1])
        args = {"relative": True, "controls": [5, 6]}
        p = plan_point_move(s, site, d, stiffness={5: 20}, **args)
        m = dict(p.motions)
        self.assertAlmostEqual(m[6][2] / m[5][2], 20 * b[6] / b[5])
        for value in (0, -1, np.inf, np.nan):
            with self.assertRaisesRegex(ValueError, "stiffness"):
                plan_point_move(s, site, d, stiffness={5: value}, **args)
        old = s.point(*site)
        p.apply()
        np.testing.assert_allclose(s.point(*site), old + d, atol=1e-14)

    def test_independent_regions_and_unreachable_pin(self):
        s = panel()
        sites = [(0, 0), (1, 1), (0, 1)]
        d = [[0, 0, 1], [0, 0, 1e-15], [0, 0, 0]]
        p = plan_point_moves(s, sites, d, relative=True, controls=[0, 15])
        self.assertEqual(p.rank, 2)
        self.assertEqual(dict(p.motions)[15][2], 1e-15)
        d[-1][-1] = 1e-25
        with self.assertRaisesRegex(RefinementError, "influences"):
            plan_point_moves(s, sites, d, relative=True, controls=[0, 15])
        self.assertFalse(p.stale)

    def test_interactive_previews(self):
        s = mixed()
        sites = [(4, 0.4, 0.6), (1, 0.2, 0.7)]
        old = np.array([s.point(*x) for x in sites])
        editor = PointEditor(s, sites)
        self.assertEqual(editor.rank, 2)
        with (
            patch.object(s, "basis", side_effect=AssertionError),
            patch.object(np.linalg, "svd", side_effect=AssertionError),
        ):
            first = editor.plan(old + [0, 0, 0.05])
            second = editor.plan(old + [0.1, 0, 0])
            np.testing.assert_array_equal(old, [s.point(*x) for x in sites])
            second.apply()
        self.assertTrue(first.stale and editor.stale)
        np.testing.assert_allclose([s.point(*x) for x in sites], old + [0.1, 0, 0], atol=1e-14)
        with self.assertRaisesRegex(ValueError, "stale"):
            editor.plan(old)

    def test_inspect_neighbor_before_commit(self):
        s = mixed(corner_rule="regular")
        h = s.insert_edge_point(1, 2)
        s.set_weight(h, 1.8)
        p = plan_point_move(s, (4, 0.1, 0.4), [0, 0, 0.1], relative=True)
        sites = [(f, u, v) for f in range(7) for u, v in ((0, 0), (0.41, 0.02), (0.7, 0.35))]
        old = np.array([s.point(*x) for x in sites])
        delta = np.array([p.offset_at(*x) for x in sites])
        self.assertGreater(np.linalg.norm(delta[4]), 1e-4)
        self.assertLessEqual(np.linalg.norm(delta, axis=1).max(), p.deviation_bound)
        p.apply()
        np.testing.assert_allclose(np.array([s.point(*x) for x in sites]) - old, delta, atol=2e-15)
        with self.assertRaisesRegex(ValueError, "stale"):
            p.offset_at(0, 0, 0)

    def test_one_sided_normal_drag(self):
        s = mixed()
        ids = s.insert_segment(4, "u", 0.53125, 0.375, 0.625, continuity=0).created
        site = 4, 0.53125, 0.5
        b = s.basis(*site)
        h = max(ids, key=lambda i: b.get(i, 0))
        s.set_control_point(h, s.control_points[h] + [0, 0, 0.13])
        pin = 4, 0.46, 0.42
        editor = PointEditor(s, [site, pin])
        left = editor.plan_normal([0.02, 0], side="-+")
        right = editor.plan_normal([0.02, 0])
        self.assertGreater(np.linalg.norm(left.offset_at(*site) - right.offset_at(*site)), 1e-3)
        np.testing.assert_allclose(
            left.offset_at(*site), 0.02 * s.normal(*site, side="-+"), atol=1e-14
        )
        np.testing.assert_allclose(left.offset_at(*pin), np.zeros(3), atol=1e-14)
        with patch.object(s, "normal", side_effect=AssertionError):
            editor.plan_normal([-0.03, 0])
        with self.assertRaisesRegex(ValueError, "distance"):
            editor.plan_normal([1, np.inf])
        left.apply()
        with self.assertRaisesRegex(ValueError, "stale"):
            editor.plan_normal([0.02, 0])

    def test_compact_bound_on_several_charts(self):
        s = mixed(corner_rule="g2")
        sites = [(4, 0.51, 0.5), (2, 0.48, 0.49)]
        controls = []
        for f, _, _ in sites:
            controls.extend(s.insert_segment(f, "v", 0.47).created)
        for i in controls[::6]:
            s.set_weight(i, 1.6)
        u, v = np.mgrid[0:1:43j, 0:1:43j]
        old = [s.point(f, u, v) for f, _, _ in sites]
        p = plan_point_moves(
            s, sites, [[0, 0, 0.02], [0, 0.03, 0]], relative=True, controls=controls
        )
        bound = p.position_bound()
        self.assertLess(bound, p.deviation_bound)
        with self.assertRaisesRegex(RefinementError, "max_deviation"):
            p.apply(max_deviation=bound / 2)
        self.assertFalse(p.stale)
        p.apply(max_deviation=bound)
        for x, (f, _, _) in zip(old, sites):
            self.assertLessEqual(np.linalg.norm(x - s.point(f, u, v), axis=2).max(), bound)
        with self.assertRaisesRegex(ValueError, "stale"):
            p.position_bound()
        for surface, site in [(s, sites[0]), (panel(), (0.5, 0.6))]:
            p = plan_point_move(surface, site, [0, 0, 0.1], relative=True)
            self.assertLessEqual(p.position_bound(), p.deviation_bound)
            self.assertGreaterEqual(p.position_bound() + 1e-14, 0.1)
