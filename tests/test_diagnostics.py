"""Analytic differential cases, one-sided edits and whole-region checks."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from mesh_surf import SplineMesh, SplinePanel


def cylinder():
    return SplinePanel(
        [[[x, y, z] for z in (0, 3)] for x, y in ((2, 0), (2, 2), (0, 2))],
        weights=np.repeat([[1], [np.sqrt(0.5)], [1]], 2, axis=1),
        degree=(2, 1),
    )


def paraboloid(sign):
    # z = (x**2 + sign*y**2)/2 in the square [-1,1]^2
    controls = [(-1, 1), (0, -1), (1, 1)]
    return SplinePanel(
        [[[x, y, (xx + sign * yy) / 2] for y, yy in controls] for x, xx in controls], degree=2
    )


def cube(rule="g2"):
    v = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    f = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (3, 2, 6, 7), (1, 5, 6, 2), (0, 3, 7, 4)]
    return SplineMesh(v, f, corner_rule=rule, weights=np.linspace(0.7, 1.3, 8))


class DifferentialTests(unittest.TestCase):
    def test_signed_cylinder_limits(self):
        s = cylinder()
        u, v = np.linspace(0, 1, 17)[:, None], np.array([0, 0.3, 0.6, 1])
        normals = s.normal(u, v)
        r = s.diagnostics(u, v, offset=-2, reference_normal=7 * normals)
        assert_allclose(r.normal, normals, atol=1e-15)
        assert_allclose(r.alignment, 1)
        assert_allclose(r.focal_interval[..., 0], -2, atol=5e-15)
        self.assertTrue(r.offset_singular.all())
        self.assertTrue(r.offset_at_risk.all())
        beyond = s.diagnostics(0.25, 0.5, offset=-3)
        self.assertFalse(beyond.offset_singular)
        self.assertTrue(beyond.offset_at_risk)
        self.assertFalse(s.diagnostics(0.25, 0.5, offset=20).offset_at_risk)
        self.assertIsNone(beyond.alignment)
        self.assertEqual(s.diagnostics([], []).focal_interval.shape, (0, 2))

    def test_both_crossings_and_saddle(self):
        s = paraboloid(1)
        r = s.diagnostics(0.5, 0.5, offset=1.25)
        assert_allclose(r.offset_factors, [-0.25, -0.25])
        self.assertGreater(r.offset_factors.prod(), 0)
        self.assertTrue(r.offset_at_risk)
        self.assertFalse(r.offset_singular)
        self.assertEqual(s.check_region(offset=1.25, max_depth=0).issues[0].reason, "offset")
        saddle = paraboloid(-1)
        assert_allclose(saddle.diagnostics(0.5, 0.5).focal_interval, [-1, 1])
        for d in (-1, 1):
            self.assertTrue(saddle.diagnostics(0.5, 0.5, offset=d).offset_singular)
            self.assertTrue(saddle.check_region(offset=0.5 * d).clear)

    def test_singular_sample_does_not_hide_neighbors(self):
        s = SplinePanel([[[x, y * (2 * x - 1), 0] for y in (0, 1)] for x in (0, 1)], degree=1)
        r = s.diagnostics([0, 0.5, 1], 0.2, reference_normal=[0, 0, 1])
        assert_array_equal(r.regular, [True, False, True])
        assert_allclose(r.alignment, [-1, np.nan, 1])
        assert_array_equal(r.area, [1, 0, 1])
        self.assertTrue(np.isnan(r.principal_curvatures[1]).all())
        self.assertTrue(np.isnan(r.focal_interval[1]).all())
        self.assertTrue(r.offset_at_risk[1])
        with self.assertRaises(ValueError):
            s.normal([0, 0.5, 1], 0.2)
        issues = s.check_region(reference_normal=[0, 0, 1]).issues
        self.assertEqual({i.reason for i in issues}, {"singular", "orientation"})

    def test_scale_and_skew(self):
        for scale in (1e-140, 1.0, 1e140):
            s = SplinePanel(
                scale * np.array([[[2 * x + y, y, 0] for y in (0, 1)] for x in (0, 1)]), degree=1
            )
            r = s.diagnostics(0.25, 0.1)
            sv = np.linalg.svd([[2, 1], [0, 1]], compute_uv=False)
            assert_allclose(r.condition_ratio, sv[1] / sv[0], rtol=1e-14)
            assert_allclose(r.area, 2 * scale * scale, rtol=1e-14, atol=0)
            assert_allclose(r.focal_interval, [-np.inf, np.inf])
            self.assertTrue(s.check_region(offset=scale, reference_normal=[0, 0, scale]).clear)

    def test_validation_and_limiting_normal(self):
        s = cube("cubic")
        self.assertTrue(np.isfinite(s.normal(0, 0, 0)).all())
        self.assertFalse(s.diagnostics(0, 0, 0).regular)
        self.assertIn("singular", {i.reason for i in s.check_region(0).issues})
        for kwargs in (
            {"offset": np.nan},
            {"offset": np.inf},
            {"offset": [0]},
            {"reference_normal": [0, 0, 0]},
            {"reference_normal": [1, 2]},
        ):
            with self.assertRaises(ValueError):
                s.check_region(0, **kwargs)
            with self.assertRaises(ValueError):
                s.diagnostics(0, 0, 0, **kwargs)
        for depth in (-1, 1.5):
            with self.assertRaises(ValueError):
                s.check_region(0, max_depth=depth)


class RegionTests(unittest.TestCase):
    def test_resolution_limit_and_witness(self):
        s = cylinder()
        r = s.check_region(offset=-1.9, max_depth=0)
        self.assertFalse(r.clear)
        self.assertEqual(r.issues[0].reason, "unresolved")
        self.assertIsNone(r.issues[0].uv)
        self.assertTrue(s.check_region(offset=-1.9).clear)
        self.assertTrue(s.check_region(offset=3).clear)
        for d in (-2.0, -2.1):
            i = s.check_region(offset=d).issues[0]
            self.assertEqual(i.reason, "offset")
            self.assertTrue(s.diagnostics(*i.uv, offset=d, side=i.side).offset_at_risk)

    def test_hidden_reversal_between_positive_samples(self):
        # dx/du = (u-a)^2 - w^2 has two simple roots inside one knot span.
        a, w = 0.3, 0.004
        x = np.r_[0, np.cumsum([a * a - w * w, a * a - w * w - a, (1 - a) ** 2 - w * w]) / 3]
        s = SplinePanel([[[t, y, 0] for y in (0, 1)] for t in x], degree=(3, 1))
        ref = [0, 0, 1]
        shallow = s.check_region(reference_normal=ref, max_depth=3)
        self.assertEqual({i.reason for i in shallow.issues}, {"unresolved"})
        deeper = s.check_region(reference_normal=ref)
        self.assertIn("orientation", {i.reason for i in deeper.issues})
        for i in deeper.issues:
            if i.reason == "orientation":
                self.assertLess(abs(i.uv[0] - a), w)

    def test_one_sided_knot_and_cache_refresh(self):
        s = SplinePanel(
            [[[x, y, 0] for y in (0, 1)] for x in (0, 1, 2)],
            degree=1,
            knots=([0, 0, 1, 2, 2], [0, 0, 1, 1]),
        )
        ref = [0, 0, 1]
        self.assertTrue(s.check_region(reference_normal=ref).clear)
        for k in (4, 5):
            p = s.control_points[k]
            s.set_control_point(k, [0.5, p[1], 0])
        self.assertTrue(s.check_region().clear)
        self.assertEqual(s.diagnostics(1, 0.5, side="-+", reference_normal=ref).alignment, 1)
        self.assertEqual(s.diagnostics(1, 0.5, side="++", reference_normal=ref).alignment, -1)
        i = s.check_region(reference_normal=ref, max_depth=0).issues[0]
        self.assertEqual(i.reason, "orientation")
        self.assertEqual(i.bounds, s.cells[1])
        self.assertEqual(i.side, "++")

    def test_local_panel_knots_and_chart_orientation(self):
        x, y = np.meshgrid(np.linspace(0, 1, 11), np.linspace(0, 1, 11), indexing="ij")
        s = SplinePanel(np.stack((x, y, x * 0), axis=-1))
        s.plan_insertion(0.5625, 0.49, axis="u").apply()
        self.assertTrue(s.check_region(reference_normal=[0, 0, 1], offset=2.0).clear)
        mesh = SplineMesh(
            [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0.7)],
            [(0, 1, 2, 3), (1, 4, 2)],
            corner_rule="g2",
        )
        for f in range(2):
            for chart in mesh.charts(f):
                self.assertTrue(mesh.check_region(chart, reference_normal=[0, 0, 1]).clear)

    def test_narrow_fold_between_grid_sites(self):
        s = SplineMesh([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [(0, 1, 2, 3)])
        for _ in range(7):
            h = s.insert_vertex_point(0)
        p = s.control_points[h]
        s.set_control_point(h, p + [2 * 0.25 * 4**-6, 0, 0])
        ref = [0, 0, 1]
        u, v = np.meshgrid(*([np.linspace(0, 1, 65)] * 2))
        self.assertTrue((s.diagnostics(0, u, v, reference_normal=ref).alignment > 0).all())
        i = s.check_region(0, reference_normal=ref).issues[0]
        self.assertEqual(i.reason, "orientation")
        self.assertLess(max(i.uv), 0.0001)
        self.assertLess(s.diagnostics(0, *i.uv, reference_normal=ref, side=i.side).alignment, 0)
        s.set_control_point(h, p)
        self.assertTrue(s.check_region(0, reference_normal=ref).clear)

    def test_weighted_g2_with_smooth_crease_and_lr_edits(self):
        s = cube()
        self.assertTrue(s.check_region(0, offset=0.1).clear)
        self.assertIn("offset", {i.reason for i in s.check_region(0, offset=0.2).issues})
        for h in (
            s.insert_vertex_point(0),
            s.insert_face_point(0),
            s.insert_edge_point(0, 1),
            s.set_crease(0, 1),
        ):
            s.set_control_point(h, s.control_points[h] + [0, 0, 0.02])
            s.set_weight(h, 1.01)
        edit = s.insert_segment(0, "u", 0.53125, 0.375, 0.625, continuity=1)
        w = s.basis(0, 0.53125, 0.5)
        k = max(edit.created, key=lambda i: w.get(i, 0))
        s.set_control_point(k, s.control_points[k] + [0, 0, 0.01])
        self.assertTrue(s.check_region(0, offset=0.01).clear)
        s.set_control_point(k, s.control_points[k] + [0, 0, 0.7])
        check = s.check_region(0, offset=0.01)
        self.assertIn("offset", {i.reason for i in check.issues})
