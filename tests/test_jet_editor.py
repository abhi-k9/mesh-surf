"""Mixed derivative constraints and reusable CAD editing operations."""

import unittest

import numpy as np

from mesh_surf import JetConstraint, JetEditor, RefinementError, SiteEditor

if __package__:
    from .test_move import panel
    from .test_spline_mesh import mixed
else:
    from test_move import panel
    from test_spline_mesh import mixed


class JetEditorTests(unittest.TestCase):
    def test_prescribe_complete_jet(self):
        for s, site in ((panel(), (0.5, 0.5)), (mixed(), (4, 0.5, 0.5))):
            if len(site) == 3:
                s.insert_segment(4, "u", 0.47)
            initial = s.derivatives(*site)
            editor = JetEditor(s, [JetConstraint(site, k) for k in initial._fields])
            self.assertEqual(editor.rank, 6)
            target = np.array(initial)
            target[1, 2] += 0.02
            target[4, 1] -= 0.03
            move = editor.plan(target)
            move.apply()
            np.testing.assert_allclose(s.derivatives(*site), target, atol=1e-11)
            with self.assertRaisesRegex(ValueError, "stale"):
                editor.plan(target)

    def test_incompatible_tangents(self):
        c = JetConstraint((0.4, 0.4), "du")
        with self.assertRaisesRegex(RefinementError, "incompatible"):
            JetEditor(panel(), [c, c]).plan([[1, 0, 0], [0, 1, 0]], relative=True)
        with self.assertRaisesRegex(ValueError, "component"):
            JetConstraint((0, 0), "dx")

    def test_component_budgets(self):
        s = panel()
        site = (0.47, 0.32)
        editor = JetEditor(s, [JetConstraint(site, k) for k in ("point", "du", "duv")])
        p = editor.plan([[0.01, 0, 0], [0, 0, 0], [0, 0, 0]], relative=True)
        self.assertEqual(max(p.residuals), p.residual)
        self.assertEqual(len(p.residuals), 3)
        self.assertGreater(p.residual, 0)
        with self.assertRaisesRegex(ValueError, "constraint"):
            p.apply(max_residual=[1, 2])
        with self.assertRaisesRegex(RefinementError, "constraint"):
            p.apply(max_residual=[0, 0, 0])
        self.assertFalse(p.stale)
        p.apply(max_residual=[1e-12, 1e-10, 1e-8])

    def test_preview_curvature(self):
        s = panel()
        site = 0.5, 0.5
        p = JetEditor(s, [JetConstraint(site, "duu")]).plan([[0, 0, 2]], relative=True)
        args = np.linspace(0.2, 0.8, 13), 0.5
        jets = p.derivatives(*args)
        shape = p.shape_operator(*args)
        k = p.principal_curvatures(*args)
        self.assertGreater(abs(k).max(), 0.01)
        p.apply()
        np.testing.assert_allclose(s.derivatives(*args), jets, atol=1e-13)
        np.testing.assert_allclose(s.shape_operator(*args), shape, atol=1e-13)
        np.testing.assert_allclose(s.principal_curvatures(*args), k, atol=1e-13)
        with self.assertRaisesRegex(ValueError, "stale"):
            p.shape_operator(*site)

    def test_translate_without_changing_curvature(self):
        s = mixed(corner_rule="g2")
        ids = s.insert_segment(4, "u", 0.49).created
        site = 4, 0.53, 0.45
        jet = s.derivatives(*site)
        editor = SiteEditor(s, site, order=2, controls=ids)
        d = np.array([0, 0, 0.001])
        p = editor.plan_offset(d)
        np.testing.assert_allclose(p.derivatives(*site).point, jet.point + d, atol=2e-13)
        np.testing.assert_allclose(p.derivatives(*site)[1:], jet[1:], atol=2e-11)
        np.testing.assert_allclose(p.shape_operator(*site), s.shape_operator(*site), atol=2e-11)
        self.assertTrue(set(p.apply()) <= set(ids))
        with self.assertRaisesRegex(ValueError, "order"):
            SiteEditor(s, site, order=3)

    def test_rotate_complete_local_shape(self):
        s = mixed(corner_rule="regular")
        s.insert_segment(4, "u", 0.47)
        site = (4, 0.47, 0.55)
        editor = SiteEditor(s, site, order=2)
        jet = s.derivatives(*site)
        t = 0.07
        p = editor.plan_rotation([0, 2, 0], t)
        c, z = np.cos(t), np.sin(t)
        rot = np.array([[c, 0, z], [0, 1, 0], [-z, 0, c]])
        proposed = p.derivatives(*site)
        np.testing.assert_allclose(proposed.point, jet.point, atol=1e-13)
        np.testing.assert_allclose(proposed[1:], jet[1:] @ rot.T, atol=2e-11)
        np.testing.assert_allclose(
            s.principal_curvatures(*site), p.principal_curvatures(*site), atol=2e-11
        )
        with self.assertRaises(ValueError):
            editor.plan_rotation([0, 0, 0], 1)

    def test_target_normal_and_opposite(self):
        s = panel()
        site = (0.4, 0.5)
        editor = SiteEditor(s, site)
        old = s.frame(*site)
        for n in ([0.01, 0, 1], -old.normal, old.normal):
            p = editor.plan_normal(n)
            f = p.frame(*site)
            np.testing.assert_allclose(f.normal, n / np.linalg.norm(n), atol=1e-13)
            np.testing.assert_allclose(f.point, old.point, atol=1e-14)
            before = np.array([old.du, old.dv])
            after = np.array([f.du, f.dv])
            np.testing.assert_allclose(before @ before.T, after @ after.T, atol=1e-12)
        self.assertFalse(editor.plan_normal(-old.normal).check_motion().clear)

    def test_curvature_form_on_nonorthogonal_chart(self):
        s = mixed(corner_rule="g2")
        ids = s.insert_segment(4, "u", 0.49).created
        site = (4, 0.49, 0.53)
        editor = SiteEditor(s, site, order=2, controls=ids)
        old = s.frame(*site)
        x = old.du / np.linalg.norm(old.du)
        basis = np.stack([x, np.cross(old.normal, x)])
        target = np.array([[0.07, -0.015], [-0.015, -0.02]])
        p = editor.plan_curvature(target)
        np.testing.assert_allclose(p.frame(*site), old, atol=2e-12)
        np.testing.assert_allclose(p.shape_operator(*site), basis.T @ target @ basis, atol=2e-11)
        for bad in ([1, 2], [[0, 1], [0, 0]], [[1, 0], [0, np.inf]]):
            with self.assertRaisesRegex(ValueError, "symmetric"):
                editor.plan_curvature(bad)
        with self.assertRaisesRegex(ValueError, "order"):
            SiteEditor(s, site).plan_curvature(target)

    def test_aim_principal_axes(self):
        s = panel()
        site = (0.48, 0.57)
        editor = SiteEditor(s, site, order=2)
        p = editor.plan_principal(0.25, -0.18, direction=[3, 4, 20])
        k = p.shape_operator(*site)
        np.testing.assert_allclose(k @ [3, 4, 0], [0.75, 1, 0], atol=1e-12)
        np.testing.assert_allclose(p.principal_curvatures(*site), [-0.18, 0.25], atol=1e-13)
        with self.assertRaisesRegex(ValueError, "projection"):
            editor.plan_principal(1, 0, direction=[0, 0, 1])
        q = editor.plan_principal(0.2, 0.2, direction=[0, 0, 1])
        np.testing.assert_allclose(q.principal_curvatures(*site), [0.2, 0.2], atol=1e-12)

    def test_extra_pins_preserve_neighbor_frame(self):
        s = panel()
        site = (0.42, 0.56)
        neighbor = (0.91, 0.09)
        pins = [JetConstraint(neighbor, key) for key in ("point", "du", "dv")]
        editor = SiteEditor(s, site, pins=pins)
        old = s.frame(*neighbor)
        for p in (
            editor.plan_normal([0.1, 0, 1]),
            editor.plan_offset([0, 0, 0.01]),
            editor.plan(s.derivatives(*site)[:3]),
        ):
            self.assertEqual(len(p.residuals), 6)
            np.testing.assert_allclose(p.frame(*neighbor), old, atol=2e-13)
        with self.assertRaisesRegex(RefinementError, "incompatible"):
            SiteEditor(s, site, pins=[JetConstraint(site)]).plan_offset([1, 0, 0])
