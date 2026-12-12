"""Curvature continuity, positive controls and edit behavior on connected cages."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from mesh_surf import RefinementError, SplineMesh, SplinePanel


def cube(rule="g2"):
    v = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
    f = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (3, 2, 6, 7), (1, 5, 6, 2), (0, 3, 7, 4)]
    return SplineMesh(v, f, corner_rule=rule, weights=np.linspace(0.7, 1.3, 8))


def fan(n):
    angle = np.arange(n) * (2 * np.pi / n)
    rays = np.column_stack((np.cos(angle), np.sin(angle)))
    x, y = np.vstack((np.zeros(2), rays, rays + np.roll(rays, -1, axis=0))).T
    faces = [(0, i + 1, i + 1 + n, (i + 1) % n + 1) for i in range(n)]
    return SplineMesh(
        np.column_stack((x, y, 0.2 * x * y + 0.14 * x * x)),
        faces,
        weights=np.linspace(0.8, 1.2, len(x)),
        corner_rule="g2",
    )


class GeometricContinuityTests(unittest.TestCase):
    def test_model_space_operator_on_rational_cylinder(self):
        p = [[[x, y, z] for z in (0, 3)] for x, y in ((2, 0), (2, 2), (0, 2))]
        w = np.repeat([[1], [np.sqrt(0.5)], [1]], 2, axis=1)
        s = SplinePanel(p, weights=w, degree=(2, 1))
        t = np.linspace(0, 1, 41)
        op = s.shape_operator(t, 0.25)
        normal = s.normal(t, 0.25)
        tangent = np.cross([0, 0, 1], normal)
        assert_allclose(op, -0.5 * tangent[:, :, None] * tangent[:, None, :], atol=2e-15, rtol=0)
        self.assertEqual(s.shape_operator([], []).shape, (0, 3, 3))
        with self.assertRaises(ValueError):
            cube("cubic").shape_operator(0, 0, 0)

    def test_weighted_cube_across_spoke_and_internal_seams(self):
        t = np.linspace(0.0, 1.0, 129)
        old = cube("regular")
        self.assertGreater(
            abs(old.shape_operator(0, t, 0) - old.shape_operator(2, 0, t)).max(), 0.1
        )
        s = cube()
        self.assertEqual(s.corner_rule, "g2")
        assert_allclose(s.shape_operator(0, t, 0), s.shape_operator(2, 0, t), atol=5e-12, rtol=0)
        for f in range(6):
            assert_allclose(
                s.shape_operator(f, t, 0.5, side="+-"),
                s.shape_operator(f, t, 0.5),
                atol=8e-12,
                rtol=0,
            )
            assert_allclose(
                s.shape_operator(f, 0.5, t, side="-+"),
                s.shape_operator(f, 0.5, t),
                atol=8e-12,
                rtol=0,
            )
        self.assertEqual(s.shape_operator(0, np.zeros((0, 1)), t).shape, (0, len(t), 3, 3))

    def test_alternating_corner_mode_survives(self):
        # The unmodified valence-three subdivision mask kills this cube mode.
        s = cube()
        points = np.array(list(s.control_points.values()))
        s = SplineMesh(points, s.faces, corner_rule="g2")
        signs = (-1.0) ** points.sum(axis=1)
        p = s.point(0, 0, 0)
        for i in range(8):
            s.set_control_point(i, points[i] + [0, 0, 0.1 * signs[i]])
        self.assertGreater(abs(s.point(0, 0, 0)[2] - p[2]), 0.001)

    def test_high_valence_after_smooth_edits(self):
        for n in (3, 5, 8, 16):
            s = fan(n)
            t = np.r_[np.linspace(0, 1, 79), 1e-12, 0.14 * 4.0 ** (-np.arange(7))]
            controls = []
            for j in range(7):
                h = s.insert_vertex_point(0)
                controls.append(h)
                s.set_control_point(h, s.control_points[h] + [0, 0, 0.002 * 16 ** (-j)])
            h = s.insert_edge_point(0, 1)
            s.set_weight(h, 1.05)
            s.set_control_point(h, s.control_points[h] + [0.02, 0.01, 0.03])
            assert_allclose(
                s.shape_operator(0, t, 0), s.shape_operator(n - 1, 0, t), rtol=0, atol=3e-10
            )
            for u in t[-7:]:
                w = s.basis(0, u, 0)
                self.assertLessEqual(len(set(w).intersection(controls)), 2)
                self.assertGreaterEqual(min(w.values()), 0)
                self.assertAlmostEqual(sum(w.values()), 1)

    def test_crease_is_local_and_reversible(self):
        s = cube()
        t = np.linspace(0, 1, 81)
        ref = s.shape_operator(0, t, 0)
        h = s.set_crease(0, 1)
        assert_array_equal(ref, s.shape_operator(0, t, 0))
        s.set_control_point(h, s.control_points[h] + [0, 0, 0.25])
        s.set_weight(h, 1.06)
        assert_allclose(s.point(0, t, 0), s.point(2, 0, t), atol=2e-14, rtol=0)
        self.assertGreater(abs(s.normal(0, t, 0) - s.normal(2, 0, t)).max(), 0.02)
        assert_allclose(s.shape_operator(0, 0, t), s.shape_operator(5, t, 0), atol=8e-12, rtol=0)
        with self.assertRaises(RefinementError):
            s.set_crease(0, 1, False)
        s.set_crease(0, 1, False, tolerance=s.crease_removal_bound(0, 1))
        assert_array_equal(ref, s.shape_operator(0, t, 0))

    def test_lr_transfer_and_one_sided_curvature(self):
        s = cube()
        h = s.insert_face_point(0)
        s.set_control_point(h, s.control_points[h] + [0, 0.02, 0.04])
        s.set_weight(h, 1.1)
        t = np.linspace(0.26, 0.74, 65)
        ref = s.derivatives(0, t, 0.5)
        edit = s.insert_segment(0, "u", 0.53125, 0.375, 0.625, continuity=1)
        self.assertEqual(edit.retired, (h,))
        for a, b in zip(ref, s.derivatives(0, t, 0.5)):
            assert_allclose(a, b, rtol=0, atol=5e-12)
        w = s.basis(0, 0.53125, 0.5)
        k = max(edit.created, key=lambda i: w.get(i, 0))
        s.set_control_point(k, s.control_points[k] + [0, 0, 0.015])
        assert_allclose(s.normal(0, 0.53125, 0.5, side="-+"), s.normal(0, 0.53125, 0.5), atol=1e-13)
        self.assertGreater(
            abs(
                s.shape_operator(0, 0.53125, 0.5, side="-+") - s.shape_operator(0, 0.53125, 0.5)
            ).max(),
            0.1,
        )
        assert_allclose(s.shape_operator(0, t, 0), s.shape_operator(2, 0, t), atol=5e-12, rtol=0)

    def test_mixed_charts_and_edited_batch_partials(self):
        s = SplineMesh(
            [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0.8)],
            [(0, 1, 2, 3), (1, 4, 2)],
            weights=[1, 0.8, 1.3, 0.75, 1],
            corner_rule="g2",
        )
        h = s.insert_face_point(1)
        s.set_control_point(h, s.control_points[h] + [0, 0, 0.018])
        s.set_weight(h, 0.95)
        t = np.linspace(0, 1, 91)
        assert_allclose(s.shape_operator(4, 1, t), s.shape_operator(5, t, 1), rtol=0, atol=4e-11)
        u, v = np.linspace(0.82, 0.88, 67), np.linspace(0.97, 0.92, 67)
        jet = s.derivatives(4, u, v)
        for j in (0, 19, 66):
            for actual, expected in zip(jet, s.derivatives(4, u[j], v[j])):
                assert_allclose(actual[j], expected, atol=3e-13, rtol=0)
        for a, b, targets in (
            (1e-6, 0, (jet.du, jet.duu, jet.duv)),
            (0, 1e-6, (jet.dv, jet.duv, jet.dvv)),
        ):
            for plus, minus, expected in zip(
                s.derivatives(4, u + a, v + b), s.derivatives(4, u - a, v - b), targets
            ):
                assert_allclose((plus - minus) / 2e-6, expected, rtol=0, atol=3e-7)

    def test_insertion_preserves_jet_and_positive_influence(self):
        s = cube()
        u = np.linspace(0, 1, 33)
        v = u**2
        before = s.derivatives(0, u, v)
        for add, site in (
            (s.insert_vertex_point, (0,)),
            (s.insert_edge_point, (0, 1)),
            (s.insert_face_point, (0,)),
        ):
            h = add(*site)
            for a, b in zip(before, s.derivatives(0, u, v)):
                assert_allclose(a, b, atol=1e-12, rtol=0)
            s.set_control_point(h, s.control_points[h] + [0.03, 0.01, -0.02])
            s.set_weight(h, 0.91)
            before = s.derivatives(0, u, v)
        points = s.control_points
        for x, y, p in zip(u, v, before.point):
            w = s.basis(0, x, y)
            self.assertGreaterEqual(min(w.values()), 0)
            self.assertAlmostEqual(sum(w.values()), 1)
            assert_allclose(p, sum(points[i] * a for i, a in w.items()), atol=1e-14, rtol=0)

    def test_high_degree_rectangular_panel_batch(self):
        rng = np.random.default_rng(76)
        s = SplinePanel(
            rng.normal(size=(8, 4, 3)), weights=rng.uniform(0.75, 1.25, (8, 4)), degree=(7, 3)
        )
        u, v = rng.random((2, 34))
        jet = s.derivatives(u, v)
        for j in (0, 14, 33):
            for batch, single in zip(jet, s.derivatives(u[j], v[j])):
                assert_allclose(batch[j], single, atol=2e-13, rtol=1e-13)

    def test_uniform_grid_is_unchanged(self):
        v = np.random.default_rng(19).normal(size=(25, 3))
        faces = [(i, i + 5, i + 6, i + 1) for i in range(20) if i % 5 != 4]
        a, b = SplineMesh(v, faces), SplineMesh(v, faces, corner_rule="g2")
        t = np.linspace(0, 1, 45)
        for f in range(len(faces)):
            assert_array_equal(a.derivatives(f, t, 1 - t), b.derivatives(f, t, 1 - t))
