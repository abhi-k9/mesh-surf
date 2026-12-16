"""Checked control-space moves on panels and connected cages."""

import unittest

import numpy as np

from mesh_surf import (
    ControlConstraint,
    JetConstraint,
    JetEditor,
    RefinementError,
    SplinePanel,
    plan_control_moves,
    plan_point_moves,
)
from mesh_surf._motion import displacement

if __package__:
    from .test_motion import square
    from .test_move import panel
    from .test_spline_mesh import mixed
else:
    from test_motion import square
    from test_move import panel
    from test_spline_mesh import mixed


class ControlMoveTests(unittest.TestCase):
    def test_commit_multiple_controls(self):
        for s in (panel(), mixed()):
            before = s.control_points
            weights = s.weights
            target = {0: before[0] + [0, 0, 0.05], 1: before[1] - [0, 0, 0.01]}
            p = plan_control_moves(s, target)
            with self.assertRaises(ValueError):
                plan_control_moves(s, {0: target[0], -1: target[1]})
            self.assertEqual(p.apply(), (0, 1))
            self.assertEqual(weights, s.weights)
            for i, x in s.control_points.items():
                np.testing.assert_allclose(x, target.get(i, before[i]), atol=1e-13)

    def test_fold_rejected(self):
        s = square()
        p = plan_control_moves(s, {3: [-2, 0, 0]}, relative=True)
        with self.assertRaisesRegex(RefinementError, "motion"):
            p.apply(guard=p.check_motion())
        self.assertFalse(p.stale)
        p.limit_motion(steps=6).apply()
        self.assertGreater(s.point(1, 1)[0], 0)

    def test_compensate_manual_move_to_hold_a_surface_frame(self):
        s = panel()
        site = (0.5, 0.5)
        old = s.frame(*site)
        constraints = [
            ControlConstraint(5),
            *(JetConstraint(site, k) for k in ("point", "du", "dv")),
        ]
        target = s.control_points[5] + [0, 0, 0.04]
        p = JetEditor(s, constraints).plan([target, *old[:3]])
        self.assertGreater(len(p.motions), 1)
        p.apply()
        np.testing.assert_allclose(s.control_points[5], target, atol=1e-13)
        np.testing.assert_allclose(s.frame(*site), old, atol=1e-13)
        with self.assertRaises(ValueError):
            JetEditor(s, [ControlConstraint(-1)])

    def test_extracted_panel_bound(self):
        x, y = np.mgrid[:7, :7]
        s = SplinePanel(np.stack([x, y, 0 * x], axis=2), weights=1 + 0.03 * x)
        p = plan_control_moves(s, {24: [0, 0, 0.1]}, relative=True)
        bound = p.position_bound()
        self.assertLess(bound, 0.06)
        u, v = np.mgrid[0:1:65j, 0:1:65j]
        peak = abs(p.frame(u, v).point[..., 2]).max()
        self.assertLessEqual(peak, bound + 1e-14)
        self.assertGreater(peak, 0.04)
        p.apply(max_deviation=bound)

    def test_shared_handle_displacement(self):
        s = mixed(corner_rule="g2")
        h = s.insert_edge_point(1, 2)
        s.set_weight(h, 1.2)
        p = plan_control_moves(s, {h: [0, 0, 0.2]}, relative=True)
        bound = p.position_bound()
        self.assertLess(bound, p.deviation_bound)
        u, v = np.mgrid[0:1:33j, 0:1:33j]
        for f in s.control_charts(h):
            d = p.offset_derivatives(f, u, v).point
            self.assertLessEqual(np.linalg.norm(d, axis=2).max(), bound)

    def test_local_panel_check_materializes_one_cell(self):
        x, y = np.mgrid[:12, :12]
        s = SplinePanel(np.stack([x, y, 0 * x], axis=2), degree=2)
        p = plan_control_moves(s, {0: [0, 0, 0.01]}, relative=True)
        self.assertEqual(len(s._cells), 0)
        self.assertTrue(p.check_motion().clear)
        self.assertEqual(len(s._cells), 1)
        self.assertEqual(len(s.cells), 100)

    def test_lazy_displacement(self):
        x, y = np.mgrid[:12, :12]
        s = SplinePanel(np.stack([x, y, 0 * x], axis=2), degree=2)
        p = plan_control_moves(s, {0: [0, 0, 0.1]}, relative=True)
        field = displacement(p)
        self.assertEqual(len(field._values.cache), 0)
        np.testing.assert_allclose(field.point(0, 0), [0, 0, 0.1])
        self.assertEqual(len(field._values.cache), 9)
        np.testing.assert_array_equal(p.frame(1, 1), s.frame(1, 1))

    def test_tiny_turn_uses_incremental_partials(self):
        s = SplinePanel([[[i, j, i + j] for j in range(2)] for i in range(2)], degree=1)
        dz = 1e-17
        p = plan_control_moves(s, {0: [0, 0, dz]}, relative=True)
        # Both endpoint partials round to their starting values.
        np.testing.assert_array_equal(s.frame(0.5, 0.5).du, p.frame(0.5, 0.5).du)
        w = p.check_motion(max_angle=0, max_probes=1).witness
        self.assertEqual(w.reason, "angle")
        self.assertAlmostEqual(w.value / dz, np.sqrt(2) / 6, places=12)

    def test_large_z_change_cannot_mask_conflicting_x_requests(self):
        s = panel()
        sites = [(0.3, 0.4), (0.6, 0.7), (0.6, 0.7)]
        offsets = [[0, 0, 1e7], [1e-5, 0, 0], [0, 0, 0]]
        with self.assertRaisesRegex(RefinementError, "incompatible"):
            plan_point_moves(s, sites, offsets, relative=True)
        offsets[-1] = offsets[1]
        p = plan_point_moves(s, sites, offsets, relative=True)
        self.assertAlmostEqual(p.offset_at(*sites[1])[0], 1e-5, places=15)
