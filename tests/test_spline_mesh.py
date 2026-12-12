import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from mesh_surf import RefinementError, SplineMesh, SplinePanel


def cube(**kwargs):
    vertices = [
        (0, 0, 0),
        (1, 0, 0),
        (1, 1, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (1, 1, 1),
        (0, 1, 1),
    ]
    faces = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (3, 2, 6, 7), (1, 5, 6, 2), (0, 3, 7, 4)]
    return SplineMesh(vertices, faces, weights=np.linspace(0.8, 1.2, 8), **kwargs)


def mixed(**kwargs):
    return SplineMesh(
        [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0.7)],
        [(0, 1, 2, 3), (1, 4, 2)],
        weights=[1, 0.8, 1.3, 0.75, 1],
        **kwargs,
    )


class CurvatureTests(unittest.TestCase):
    def test_rational_cylinder_and_nonorthogonal_saddle(self):
        # A rational quadratic quarter-circle extruded along z.
        p = np.array([[[x, y, z] for z in (0, 7)] for x, y in ((2, 0), (2, 2), (0, 2))])
        w = np.repeat([[1], [np.sqrt(0.5)], [1]], 2, axis=1)
        panel = SplinePanel(p, weights=w, degree=(2, 1))
        k = panel.principal_curvatures(np.linspace(0, 1, 23)[:, None], [0.0, 0.6, 1.0])
        self.assertEqual(k.shape, (23, 3, 2))
        assert_allclose(k[..., 0], -0.5, atol=2e-15)
        assert_allclose(k[..., 1], 0, atol=2e-15)
        # x=u+v, y=v, z=uv. In Cartesian coordinates z=xy-y^2.
        p = [[[i + j, j, i * j] for j in (0, 1)] for i in (0, 1)]
        panel = SplinePanel(p, degree=(1, 1))
        assert_allclose(panel.principal_curvatures(0, 0), -1 + np.sqrt(2) * np.array([-1, 1]))

    def test_pole_curvature_across_incident_regular_sectors(self):
        with self.assertRaises(ValueError):
            cube(corner_rule="unknown")
        with self.assertRaises(ValueError):
            cube().principal_curvatures(0, 0, 0)
        s = cube(corner_rule="regular")
        self.assertEqual(s.corner_rule, "regular")
        self.assertEqual(s.principal_curvatures(0, [], []).shape, (0, 2))
        for k in range(2):
            ref = s.principal_curvatures(0, 0, 0)
            self.assertLess(np.max(np.abs(ref)), 10)
            for f in (0, 2, 5):
                assert_allclose(s.principal_curvatures(f, 0, 0), ref, rtol=0, atol=6e-12)
                t = np.array([1e-30, 1e-20, 1e-14])
                assert_allclose(
                    s.principal_curvatures(f, t, t / 3), np.tile(ref, (3, 1)), rtol=0, atol=2e-10
                )
            if k == 0:
                s.set_control_point(0, [-0.03, 0.04, 0.02])
                h = s.insert_vertex_point(0)
                s.set_weight(h, 0.97)
                s.set_control_point(h, s.control_points[h] + [0.01, 0, 0.02])
        flat = SplineMesh(np.zeros((4, 3)), [(0, 1, 2, 3)], corner_rule="regular")
        with self.assertRaises(ValueError):
            flat.principal_curvatures(0, 0, 0)

    def test_spoke_gluing_after_nested_insertion(self):
        s = cube(corner_rule="regular")
        t = np.r_[np.linspace(0, 1, 41), 0.15 * 4.0 ** (-np.arange(9))]
        handles = []
        for i in range(9):
            before = s.derivatives(0, t, 0)
            h = s.insert_vertex_point(0)
            handles.append(h)
            for left, right in zip(before, s.derivatives(0, t, 0)):
                assert_allclose(left, right, rtol=2e-12, atol=2e-12)
            s.set_control_point(h, s.control_points[h] + [0, 0, 0.002 * 4 ** (-i)])
        for h in (s.insert_edge_point(0, 1), s.insert_vertex_point(1)):
            s.set_control_point(h, s.control_points[h] + [0.015, 0, 0.01])
            s.set_weight(h, 1.09)
        a = s.derivatives(0, t, 0)
        b = s.derivatives(2, 0, t)
        assert_allclose(a.point, b.point, atol=2e-15, rtol=0)
        assert_allclose(a.du, b.dv, atol=2e-14, rtol=0)
        tilt = np.sign(t - 0.5) * (1 - 2 * t) ** 2
        assert_allclose(a.dv + b.du, tilt[:, None] * a.du, atol=2e-13, rtol=0)
        assert_allclose(s.normal(0, t, 0), s.normal(2, 0, t), atol=1e-12, rtol=0)
        for x in t:
            self.assertLessEqual(len(set(s.basis(0, x, 0)).intersection(handles)), 2)

    def test_weighted_saddle_at_higher_valences(self):
        for n in (5, 8, 16):
            theta = 2 * np.pi * np.arange(n) / n
            rays = np.column_stack((np.cos(theta), np.sin(theta)))
            x, y = np.vstack((np.zeros(2), rays, rays + np.roll(rays, -1, axis=0))).T
            faces = [(0, i + 1, i + 1 + n, (i + 1) % n + 1) for i in range(n)]
            s = SplineMesh(
                np.column_stack((x, y, x * x - y * y)),
                faces,
                weights=np.linspace(0.9, 1.1, len(x)),
                corner_rule="regular",
            )
            ref = s.principal_curvatures(0, 0, 0)
            self.assertLess(ref[0], 0)
            self.assertGreater(ref[1], 0)
            for f in range(n):
                assert_allclose(s.principal_curvatures(f, 0, 0), ref, rtol=0, atol=2e-11)
            h = s.insert_vertex_point(0)
            s.set_control_point(h, s.control_points[h] + [0, 0, 0.025])
            t = np.linspace(0, 0.5, 43)
            assert_allclose(s.normal(0, t, 0), s.normal(n - 1, 0, t), rtol=0, atol=2e-12)
            for u in t:
                self.assertGreaterEqual(min(s.basis(0, u, 0.07).values()), 0)

    def test_cubic_and_regular_agree_outside_corner_cells(self):
        v = [(0, 0, 0), (1, 0, 1), (1, 1, 0), (0, 1, 1)]
        f = [(0, 1, 2, 3)]
        a, b = SplineMesh(v, f), SplineMesh(v, f, corner_rule="regular")
        t = np.linspace(0, 1, 21)
        for s in (a, b):
            s.set_control_point(s.insert_face_point(0), [0.2, 0.4, 0.1])
        assert_array_equal(a.derivatives(0, t, t), b.derivatives(0, t, t))
        a, b = cube(), cube(corner_rule="regular")
        # The two rows retained from the cubic guarantee the first jet.
        for x, y in zip(a.derivatives(0, t, 0.5)[:3], b.derivatives(0, t, 0.5)[:3]):
            assert_allclose(x, y, atol=1e-14, rtol=0)

    def test_detail_chain_rule_in_all_orientations(self):
        s = cube(corner_rule="regular")
        for i in range(4):
            for h in [s.insert_vertex_point(i), s.insert_edge_point(i, (i + 1) % 4)]:
                s.set_control_point(h, s.control_points[h] + [0.02, -0.01, 0.015])
                s.set_weight(h, 0.91)
        u, v = np.array([[0.12, 0.05], [0.94, 0.17], [0.84, 0.93], [0.04, 0.66], [0.32, 0.09]]).T
        jet = s.derivatives(0, u, v)
        for axis, expected in ((0, (jet.du, jet.duu, jet.duv)), (1, (jet.dv, jet.duv, jet.dvv))):
            h = 1e-6
            du, dv = (h, 0) if axis == 0 else (0, h)
            plus, minus = s.derivatives(0, u + du, v + dv), s.derivatives(0, u - du, v - dv)
            for a, b, target in zip(plus, minus, expected):
                assert_allclose((a - b) / (2 * h), target, atol=2e-7, rtol=0)

    def test_mixed_regular_crease_and_lr_transfer(self):
        s = mixed(corner_rule="regular")
        t = np.linspace(0, 1, 29)
        for f in s.charts(1):
            assert_allclose(
                s.principal_curvatures(f, 1, 1), s.principal_curvatures(4, 1, 1), atol=1e-9, rtol=0
            )
        s.set_crease(1, 2)
        h = s.insert_face_point(1)
        s.set_control_point(h, s.control_points[h] + [0.02, 0, 0.02])
        assert_allclose(s.normal(4, 1, t), s.normal(5, t, 1), atol=5e-12, rtol=0)
        before = s.derivatives(4, t, t)
        edit = s.insert_segment(4, "v", 0.53125, 0.375, 0.625)
        for a, b in zip(s.derivatives(4, t, t), before):
            assert_allclose(a, b, rtol=0, atol=3e-12)
        self.assertEqual(len(edit.created), 26)
        self.assertIn(h, s.control_points)

    def test_crease_removal_and_positive_influence_on_regular_corner(self):
        s = cube(corner_rule="regular")
        t = np.linspace(0, 1, 67)
        for h in (s.insert_vertex_point(0), s.insert_edge_point(0, 1), s.set_crease(0, 3)):
            s.set_control_point(h, s.control_points[h] + [0.02, 0, 0.01])
        ref = s.point(0, t, 0)
        h = s.set_crease(0, 1)
        s.set_control_point(h, s.control_points[h] + [0, 0, 0.25])
        s.set_weight(h, 1.15)
        assert_allclose(s.point(0, t, 0), s.point(2, 0, t), atol=1e-14, rtol=0)
        self.assertGreater(np.linalg.norm(s.normal(0, 0.5, 0) - s.normal(2, 0, 0.5)), 0.01)
        points = s.control_points
        for x in t:
            w = s.basis(0, x, x / 3)
            self.assertGreaterEqual(min(w.values()), 0)
            self.assertAlmostEqual(sum(w.values()), 1)
            assert_allclose(
                sum(points[i] * a for i, a in w.items()), s.point(0, x, x / 3), rtol=0, atol=2e-15
            )
        bound = s.crease_removal_bound(0, 1)
        self.assertLessEqual(np.linalg.norm(ref - s.point(0, t, 0), axis=1).max(), bound)
        s.set_crease(0, 1, False, tolerance=bound)
        assert_array_equal(s.point(0, t, 0), ref)


class ConnectedCageTests(unittest.TestCase):
    def test_regular_span_matches_panel_in_original_units(self):
        rng = np.random.default_rng(170)
        p, w = rng.normal(size=(10, 10, 3)), rng.uniform(0.3, 1.6, (10, 10))
        faces = [(i, i + 10, i + 11, i + 1) for i in range(90) if i % 10 != 9]
        s = SplineMesh(p.reshape(-1, 3), faces, weights=w.ravel())
        ref = SplinePanel(p, weights=w)
        u, v = rng.random((2, 200))
        f = 4 * 9 + 5
        self.assertEqual(s.charts(f), (f,))
        a = s.derivatives(f, u, v)
        b = ref.derivatives((3 + u) / 7, (4 + v) / 7)
        for actual, expected, scale in zip(a, b, (1, 7, 7, 49, 49, 49)):
            assert_allclose(scale * actual, expected, atol=2e-12, rtol=0)

    def test_adjacent_extraordinary_points_and_singular_normals(self):
        s = cube()
        u = np.r_[0, 1e-13, 1e-9, 0.1, 0.5, 0.9, 1 - 1e-9, 1]
        for _ in range(2):
            assert_allclose(s.point(0, u, 0), s.point(2, 0, u), atol=1e-14)
            assert_allclose(s.normal(0, u, 0), s.normal(2, 0, u), atol=2e-12, rtol=0)
            assert_allclose(s.normal(0, 0, 0), s.normal(5, 0, 0), atol=2e-13)
            assert_allclose(s.normal(0, 0, 0), s.normal(0, 1e-9, 0), atol=2e-8)
            assert_array_equal(s.derivatives(0, 0, 0).du, np.zeros(3))
            s.set_control_point(0, [0.05, -0.03, 0.16])
            s.set_weight(2, 1.6)
            s.set_control_point(s.insert_vertex_point(0), [0.25, 0.23, 0.29])

    def test_deep_insertion_has_two_active_additions_and_preserves_edits(self):
        s = cube()
        far = s.point(1, 0.2, 0.3)
        handles = []
        samples = np.r_[0, 0.14 * 4.0 ** (-np.arange(12))]
        for i in range(12):
            before = s.point(0, samples, 0)
            h = s.insert_vertex_point(0)
            handles.append(h)
            assert_allclose(before, s.point(0, samples, 0), atol=3e-15, rtol=0)
            s.set_control_point(h, s.control_points[h] + [0, 0, 0.002 * 4 ** (-i)])
        for x in samples:
            w = s.basis(0, x, 0)
            self.assertLessEqual(len(set(handles).intersection(w)), 2)
            self.assertGreaterEqual(min(w.values()), 0)
            self.assertAlmostEqual(sum(w.values()), 1)
            assert_allclose(
                sum(v * s.control_points[k] for k, v in w.items()), s.point(0, x, 0), atol=3e-15
            )
        self.assertEqual(s.control_charts(h), (0, 2, 5))
        assert_array_equal(s.point(1, 0.2, 0.3), far)

    def test_mixed_chart_seams_and_crease_removal(self):
        s = mixed()
        self.assertEqual(s.charts(0), (0, 1, 2, 3))
        self.assertEqual(s.charts(1), (4, 5, 6))
        t = np.linspace(0, 1, 20)
        for k in [s.insert_edge_point(1, 2), s.insert_face_point(1), s.insert_vertex_point(1)]:
            s.set_control_point(k, s.control_points[k] + [0, 0, 0.01])
        for a, b in [((1, t, 0), (4, 0, t)), ((2, 0, t), (6, t, 0))]:
            assert_allclose(s.point(*a), s.point(*b), atol=1e-14)
            assert_allclose(s.normal(*a), s.normal(*b), atol=1e-13)
        for i in (4, 5):
            assert_allclose(s.normal(i, 1, 1), s.normal(6, 1, 1), atol=1e-12)
        ref = s.point(1, t, 0)
        h = s.set_crease(1, 2)
        self.assertEqual(s.set_crease(2, 1), h)
        assert_array_equal(s.point(1, t, 0), ref)
        s.set_control_point(h, s.control_points[h] + [0, 0, 0.2])
        s.set_weight(h, 1.1)
        self.assertTrue(s.is_creased(2, 1))
        folded = s.point(1, t, 0)
        assert_allclose(folded, s.point(4, 0, t), atol=1e-14)
        self.assertLess(np.dot(s.normal(1, 1, 0), s.normal(4, 0, 1)), 0.999)
        with self.assertRaisesRegex(RefinementError, "exceeds tolerance"):
            s.set_crease(1, 2, False)
        assert_array_equal(folded, s.point(1, t, 0))
        bound = s.crease_removal_bound(1, 2)
        s.set_crease(1, 2, False, tolerance=bound)
        self.assertLessEqual(np.linalg.norm(ref - folded, axis=1).max(), bound)
        assert_array_equal(s.point(1, t, 0), ref)
        self.assertFalse(s.is_creased(1, 2))
        with self.assertRaisesRegex(ValueError, "retired"):
            s.set_control_point(h, [0, 0, 0])

    def test_lr_transfer_on_weighted_cube_and_local_one_sided_jet(self):
        s = cube()
        ctr = s.insert_face_point(0)
        s.set_control_point(ctr, [0.5, 0.3, 0.35])
        s.set_weight(ctr, 1.2)
        t = np.linspace(0.2, 0.8, 37)
        u, v = np.meshgrid(t, t)
        far = s.point(0, 0.1, 0.2)
        other = s.point(2, u, v)
        before = s.derivatives(0, u, v)
        with self.assertRaises(RefinementError):
            s.insert_segment(0, "u", 0.53125, 0.375, 0.4375)
        assert_array_equal(before.point, s.point(0, u, v))
        edit = s.insert_segment(0, "u", 0.53125, 0.375, 0.625)
        self.assertEqual(len(edit.created), 26)
        self.assertEqual(edit.retired, (ctr,))
        for a, b in zip(before, s.derivatives(0, u, v)):
            assert_allclose(a, b, atol=3e-12, rtol=0)
        weights = s.basis(0, 0.54, 0.5)
        h = max(edit.created, key=lambda k: weights.get(k, 0))
        s.set_control_point(h, s.control_points[h] + [0, 0, 0.04])
        s.set_weight(h, 1.35)
        before = s.derivatives(0, u, v)
        edit = s.insert_segment(0, "u", 0.53125, 0.375, 0.625, continuity=0)
        for a, b in zip(before, s.derivatives(0, u, v)):
            assert_allclose(a, b, atol=4e-12, rtol=0)
        w = s.basis(0, 0.53125, 0.5)
        k = max(edit.created, key=lambda i: w.get(i, 0))
        s.set_control_point(k, s.control_points[k] + [0, 0, 0.04])
        left = s.derivatives(0, 0.53125, 0.5, side="-+")
        right = s.derivatives(0, 0.53125, 0.5)
        assert_allclose(left.point, right.point, atol=2e-14)
        self.assertGreater(np.linalg.norm(left.du - right.du), 0.01)
        assert_array_equal(s.point(2, u, v), other)
        assert_array_equal(s.point(0, 0.1, 0.2), far)
        self.assertEqual(s.insert_segment(0, "u", 0.53125, 0.375, 0.625, continuity=0).created, ())
        with self.assertRaises(RefinementError):
            s.insert_segment(0, "u", 0.53125, 0.375, 0.625, continuity=1)

    def test_overlapping_support_influence_bounds_and_partials(self):
        s = cube()
        handles = [
            s.insert_vertex_point(0),
            s.insert_edge_point(0, 1),
            s.set_crease(0, 1),
            s.set_crease(3, 0),
            s.insert_face_point(0),
        ]
        for h in handles:
            s.set_control_point(h, s.control_points[h] + [0, 0.03, 0.08])
            s.set_weight(h, 1.4)
        hull = s.chart_hull(0)
        p = s.control_points
        for u, v in ((0.14, 0.13), (0.42, 0.29), (0.33, 0.05), (0.67, 0.58)):
            w = s.basis(0, u, v)
            self.assertAlmostEqual(sum(w.values()), 1.0)
            self.assertGreaterEqual(min(w.values()), 0.0)
            jet = s.derivatives(0, u, v)
            assert_allclose(sum(x * p[i] for i, x in w.items()), jet.point, atol=2e-14)
            self.assertTrue(np.all(hull.min(axis=0) <= jet.point))
            self.assertTrue(np.all(hull.max(axis=0) >= jet.point))
            h = 1e-6
            a, b = s.derivatives(0, u + h, v), s.derivatives(0, u - h, v)
            for x, y, z in zip(a[:3], b[:3], (jet.du, jet.duu, jet.duv)):
                assert_allclose((x - y) / (2 * h), z, atol=2e-7)
        self.assertEqual(s.normal(0, [], []).shape, (0, 3))

    def test_mixed_chart_lr_edit_with_crease_and_smooth_sites(self):
        s = mixed()
        for k in (
            s.insert_face_point(1),
            s.insert_vertex_point(1),
            s.set_crease(1, 2),
            s.insert_edge_point(1, 2),
        ):
            s.set_control_point(k, s.control_points[k] + [0.01, -0.01, 0.04])
            s.set_weight(k, 1.25)
        chart, other, _ = s.charts(1)
        t = np.linspace(0, 1, 65)
        before = s.derivatives(chart, 0.5, t)
        untouched = s.point(other, t, t)
        with self.assertRaises(ValueError):
            s.insert_segment(chart, "v", 0.53125, continuity=0.5)
        edit = s.insert_segment(chart, "v", 0.53125, 0.375, 0.625, continuity=1)
        for expected, actual in zip(before, s.derivatives(chart, 0.5, t)):
            assert_allclose(actual, expected, atol=2e-12, rtol=0)
        w = s.basis(chart, 0.5, 0.53125)
        h = max(edit.created, key=lambda i: w.get(i, 0))
        self.assertEqual(s.control_charts(h), (chart,))
        delta = np.array([0.02, 0.03, -0.04])
        s.set_control_point(h, s.control_points[h] + delta)
        assert_allclose(
            s.point(chart, 0.5, 0.53125), before.point[34] + w[h] * delta, atol=2e-14, rtol=0
        )
        assert_array_equal(s.point(other, t, t), untouched)
        left = s.derivatives(chart, 0.5, 0.53125, side="+-")
        right = s.derivatives(chart, 0.5, 0.53125)
        assert_allclose(left.dv, right.dv, atol=2e-13, rtol=0)
        self.assertGreater(np.linalg.norm(left.dvv - right.dvv), 0.01)

    def test_invalid_cages_and_conflicting_edits(self):
        with self.assertRaisesRegex(ValueError, "boundary vertex"):
            SplineMesh(np.zeros((8, 3)), [(0, 1, 2, 3), (0, 3, 4, 5), (0, 5, 6, 7)])
        s = cube()
        s.insert_face_point(0)
        s.insert_face_point(0)
        with self.assertRaises(RefinementError):
            s.insert_segment(0, "v", 0.4)
        for op in (
            lambda: s.point(6, 0.1, 0.1),
            lambda: s.point(0, -0.1, 0),
            lambda: s.set_weight(1, 0),
            lambda: s.normal(1, 1, np.nan),
            lambda: s.insert_edge_point(0, 6),
        ):
            with self.assertRaises(ValueError):
                op()
        flat = SplineMesh(np.zeros((4, 3)), [(0, 1, 2, 3)])
        with self.assertRaisesRegex(ValueError, "normal"):
            flat.normal(0, 0.5, 0.5)
