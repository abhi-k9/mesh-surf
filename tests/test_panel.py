import unittest
from math import sqrt

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from mesh_surf import RefinementError, SplinePanel


def panel():
    knots = np.r_[np.zeros(3), np.linspace(0, 1, 9), np.ones(3)]
    a = np.array([knots[i + 1 : i + 4].mean() for i in range(11)])
    u, v = np.meshgrid(a, a, indexing="ij")
    return SplinePanel(np.stack((u, v, 0.3 * np.sin(3 * u) + 0.1 * u * v), axis=-1))


def cylinder():
    w = sqrt(0.5)
    a, b, c = np.array([[1, 0, 1], [w, w, w], [0, 1, 1]])
    arc = np.array([a, (a + 2 * b) / 3, (2 * b + c) / 3, c])
    p = np.empty((4, 4, 3))
    p[:, :, :2] = (arc[:, :2] / arc[:, 2:])[:, None, :]
    p[:, :, 2] = np.arange(4) / 3
    return SplinePanel(p, weights=np.broadcast_to(arc[:, 2, None], (4, 4)))


class PanelTests(unittest.TestCase):
    def test_flat_refinement_crossing_and_stable_handles(self):
        s = panel()
        rng = np.random.default_rng(482)
        uv = rng.random((2, 550))
        before = s.derivatives(*uv)
        old = s.control_points
        plan = s.plan_segment("u", 0.5625, 0.25, 0.75)
        self.assertEqual(len(s.control_points), 121)
        self.assertEqual(len(plan.created) - len(plan.retired), 1)
        self.assertTrue(plan.affected_cells)
        plan.apply()
        self.assertEqual(len(s.control_points), 122)
        for i in old.keys() - set(plan.retired):
            assert_array_equal(old[i], s.control_points[i])
        with self.assertRaisesRegex(ValueError, "stale"):
            plan.apply()
        with self.assertRaisesRegex(RefinementError, "17 active"):
            s.edit_segment("v", 0.5625, 0.25, 0.75)
        plan = s.plan_segment("v", 0.5625, 0.25, 0.75, extend=True)
        self.assertEqual(len(s.control_points), 122)
        self.assertLess(plan.actual.start, plan.requested.start)
        plan.apply()
        self.assertEqual(len(s.control_points), 130)
        self.assertEqual(len(s.cells), 76)
        for a, b in zip(s.derivatives(*uv), before):
            assert_allclose(a, b, atol=2e-12, rtol=0)
        for c in s.cells:
            weights = s.basis((c.u0 + c.u1) / 2, (c.v0 + c.v1) / 2)
            self.assertEqual(len(weights), 16)
            self.assertGreater(min(weights.values()), 0)
            self.assertAlmostEqual(sum(weights.values()), 1)
        same = s.edit_segment("u", 0.5625, 0.25, 0.75)
        self.assertEqual(same.created, ())
        self.assertEqual(same.affected_cells, ())

    def test_continuity_relax_edit_raise_and_tolerance(self):
        s = panel()
        u, v = np.meshgrid(np.linspace(0, 1, 51), np.linspace(0, 1, 51))
        original = s.point(u, v)
        for order in (1, 0, 1, 2):
            s.edit_segment("u", 0.5, 0.25, 0.75, continuity=order)
            assert_allclose(s.point(u, v), original, atol=2e-14)
        s.edit_segment("u", 0.5, 0.25, 0.75, continuity=0)
        # A right-side handle whose support starts on the crease.
        handle = next(
            i for i in s.control_points if s.control_support(i) == (0.5, 0.75, 0.25, 0.75)
        )
        s.set_control_point(handle, s.control_points[handle] + [0, 0, 0.03])
        creased = s.point(u, v)
        outside = (u < 0.5) | (u > 0.75) | (v < 0.25) | (v > 0.75)
        assert_allclose(creased[outside], original[outside], atol=3e-15)

        def normals():
            return [s.normal(0.5, 0.5, side=side) for side in ("++", "-+")]

        self.assertLess(np.dot(*normals()), 0.95)
        fit = s.plan_segment("u", 0.5, 0.25, 0.75, continuity=1)
        self.assertGreater(fit.deviation_bound, 0.001)
        with self.assertRaisesRegex(ValueError, "exceeds tolerance"):
            fit.apply(tolerance=0.001)
        assert_array_equal(s.point(u, v), creased)
        fit.apply(tolerance=fit.deviation_bound)
        assert_allclose(*normals(), atol=2e-13)
        self.assertLessEqual(
            np.max(np.linalg.norm(s.point(u, v) - creased, axis=-1)), fit.deviation_bound + 1e-14
        )

    def test_rational_derivatives_insertion_inverse_and_hulls(self):
        s = cylinder()
        t = np.linspace(0, 1, 35)
        u, v = np.meshgrid(t, t)
        ref = s.derivatives(u, v)
        for axis in ("u", "v"):
            for x in (0.25, 0.5, 0.75):
                s.edit_segment(axis, x, 0, 1)
        for k in (1, 0, 1, 2):
            s.edit_segment("u", 0.5, 0, 1, continuity=k)
            for actual, expected in zip(s.derivatives(u, v), ref):
                assert_allclose(actual, expected, rtol=0, atol=5e-12)
        f = s.derivatives(u, v)
        radial = f.point.copy()
        radial[..., 2] = 0
        assert_allclose(np.linalg.norm(radial, axis=-1), 1, atol=2e-14)
        assert_allclose(s.normal(u, v), radial, atol=3e-14)
        assert_allclose(f.duv, 0, atol=3e-13)
        assert_allclose(np.sum(f.du**2 + radial * f.duu, axis=-1), 0, atol=5e-12)
        self.assertEqual(s.plane_candidates([1, 0, 0], -2), ())
        self.assertEqual(len(s.plane_candidates([1, 0, 0], -0.8)), 4)
        for c in s.cells:
            hull = s.cell_hull(c)
            pt = s.point(c.u0 + 0.31 * (c.u1 - c.u0), c.v0 + 0.73 * (c.v1 - c.v0))
            self.assertTrue(np.all(hull.min(axis=(0, 1)) - 1e-14 <= pt))
            self.assertTrue(np.all(hull.max(axis=(0, 1)) + 1e-14 >= pt))
            self.assertEqual(hull.shape, (4, 4, 3))

    def test_import_unordered_curved_quad_cage_preserves_ids_and_orientation(self):
        rng = np.random.default_rng(95)
        cage = rng.normal(size=(6, 5, 3))
        w = rng.uniform(0.2, 2, size=cage.shape[:2])
        ref = SplinePanel(cage, weights=w)
        grid = rng.permutation(30).reshape(6, 5)
        points = np.empty((30, 3))
        points[grid] = cage
        weights = np.empty(30)
        weights[grid] = w
        faces = [
            (grid[i, j], grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1])
            for i in range(5)
            for j in range(4)
        ]
        rng.shuffle(faces)
        faces = [np.roll(f, i % 4) for i, f in enumerate(faces)]
        s = SplinePanel.from_mesh(points, faces, corner=grid[0, 0], weights=weights)
        u, v = rng.random((2, 80))
        assert_allclose(s.point(u, v), ref.point(u, v), atol=1e-14)
        s.set_control_point(grid[2, 2], [1, 2, 3])
        ref.set_control_point(2 * 5 + 2, [1, 2, 3])
        assert_allclose(s.point(u, v), ref.point(u, v), atol=1e-14)
        with self.assertRaisesRegex(ValueError, "corner"):
            SplinePanel.from_mesh(points, faces, corner=grid[2, 2])
        with self.assertRaisesRegex(ValueError, "quad"):
            SplinePanel.from_mesh(points, [faces[0][:3]])

    def test_repeated_insertion_on_one_small_feature(self):
        s = panel()
        u, v = np.meshgrid(np.linspace(0.49, 0.59, 23), np.linspace(0.2, 0.8, 9))
        before = s.point(u, v)
        far = s.point(0.9, 0.05)
        initial_count = len(s.control_points)
        for depth in range(1, 9):
            x = 0.5 + 0.125 * 2 ** (-depth)
            plan = s.edit_segment("u", x, 0.25, 0.75)
            self.assertEqual(len(plan.created) - len(plan.retired), 1)
            self.assertTrue(all(0.25 <= c.v0 < c.v1 <= 0.75 for c in plan.affected_cells))
            self.assertEqual(len(s.basis(0.5 + 0.125 * 2 ** (-depth - 1), 0.56)), 16)
        self.assertEqual(len(s.control_points), initial_count + 8)
        assert_allclose(s.point(u, v), before, atol=1e-14)
        assert_array_equal(s.point(0.9, 0.05), far)

    def test_nonuniform_parameters_degree_and_weight_change(self):
        s = SplinePanel(
            np.array([[(1e8 + i, j / 3, (i * j) / 7) for j in range(4)] for i in range(3)]),
            degree=(1, 2),
            knots=([2, 2, 3, 7, 7], [1, 1, 1, 3, 4, 4, 4]),
        )
        self.assertEqual(s.degree, (1, 2))
        self.assertEqual(s.domain, (2, 7, 1, 4))
        s.set_weight(5, 1.6)
        u, v = 2.4, 2.7
        w = s.basis(u, v)
        assert_allclose(
            sum(x * s.control_points[i] for i, x in w.items()), s.point(u, v), atol=3e-8, rtol=0
        )
        before = s.derivatives(u, v)
        s.edit_segment("u", 2.5, 1, 4)
        for x, y in zip(before, s.derivatives(u, v)):
            assert_allclose(x, y, atol=2e-14)
        f = s.derivatives(u, v)
        h = 1e-5
        assert_allclose(
            (s.derivatives(u + h, v).du - s.derivatives(u - h, v).du) / (2 * h), f.duu, atol=2e-8
        )
        self.assertEqual(s.point([], []).shape, (0, 3))
        self.assertEqual(s.normal([], []).shape, (0, 3))

    def test_adjacent_representable_knots_keep_the_correct_parent_cell(self):
        s = panel()
        x = np.nextafter(0.5, 0.0)
        u, v = np.array([x, 0.5, 0.501]), 0.51
        before = s.point(u, v)
        s.edit_segment("u", x, 0.25, 0.75)
        for order in (1, 2):
            s.edit_segment("u", 0.5, 0.25, 0.75, continuity=order)
            for side in ("-+", "++"):
                assert_allclose(s.point(u, v, side=side), before, rtol=0, atol=2e-14)

    def test_cursor_and_full_reversal(self):
        for axis, u, v in (("u", 0.5625, 0.5), ("v", 0.5, 0.5625)):
            s = panel()
            uv = np.random.default_rng(44).random((2, 100))
            original, segments, cells = s.derivatives(*uv), s.segments, s.cells
            plan = s.plan_insertion(u, v, axis=axis)
            self.assertEqual((plan.actual.start, plan.actual.end), (0.25, 0.75))
            self.assertEqual(len(plan.created) - len(plan.retired), 1)
            plan.apply()
            with self.assertRaisesRegex(RefinementError, "on a knot"):
                s.plan_insertion(u, v, axis=axis)
            self.assertGreater(max(s.basis(u, v).get(i, 0) for i in plan.created), 0.4)
            s.edit_segment(axis, 0.5625, 0.25, 0.75, continuity=3)
            self.assertEqual(s.cells, cells)
            self.assertEqual(s.segments, segments)
            self.assertEqual(len(s.control_points), 121)
            for ref, actual in zip(original, s.derivatives(*uv)):
                assert_allclose(actual, ref, atol=2e-12, rtol=0)

    def test_incomplete_crease_and_unsupported_t_are_rejected(self):
        s = panel()
        s.edit_segment("u", 0.5, 0.25, 0.75, continuity=0)
        before = s.segments
        with self.assertRaisesRegex(RefinementError, "declared continuity"):
            s.edit_segment("u", 0.5, 0.375, 0.625, continuity=2)
        self.assertEqual(s.segments, before)
        s = panel()
        s.edit_segment("u", 0.5625, 0, 1)
        s.edit_segment("v", 0.5625, 0, 0.5625)
        before = s.segments
        with self.assertRaisesRegex(RefinementError, "transverse"):
            s.edit_segment("u", 0.5625, 0, 1, continuity=3)
        self.assertEqual(s.segments, before)
        s.edit_segment("v", 0.5625, 0, 0.5625, continuity=3)
        s.edit_segment("u", 0.5625, 0, 1, continuity=3)
        self.assertEqual(s.segments, panel().segments)

    def test_rational_removal_bound_and_light_controls(self):
        rng = np.random.default_rng(13)
        points = rng.normal(size=(11, 11, 3))
        uv = np.meshgrid(np.linspace(0.25, 0.75, 111), np.linspace(0.25, 0.75, 103))
        s = SplinePanel(points, weights=10 ** rng.uniform(0, 9, (11, 11)))
        before = s.point(*uv)
        s.edit_segment("v", 0.451, 0, 1, continuity=0)
        s.edit_segment("v", 0.451, 0, 1, continuity=3)
        assert_allclose(s.point(*uv), before, rtol=0, atol=1e-12)

        s = SplinePanel(points, weights=rng.uniform(0.5, 2, (11, 11)))
        edit = s.edit_segment("u", 0.5625, 0.25, 0.75)
        i = max(edit.created, key=lambda k: s.basis(0.56, 0.5).get(k, 0))
        s.set_weight(i, s.weights[i] * 1.1)
        before = s.point(*uv)
        removal = s.plan_segment("u", 0.5625, 0.25, 0.75, continuity=3)
        self.assertGreater(removal.deviation_bound, 1e-4)
        with self.assertRaisesRegex(ValueError, "exceeds tolerance"):
            removal.apply()
        assert_array_equal(s.point(*uv), before)
        removal.apply(tolerance=removal.deviation_bound)
        error = np.max(np.linalg.norm(s.point(*uv) - before, axis=-1))
        self.assertLessEqual(error, removal.deviation_bound + 1e-14)

    def test_narrow_span_derivatives_and_batch_consistency(self):
        rng = np.random.default_rng(320)
        s = SplinePanel(rng.normal(size=(11, 11, 3)), weights=rng.uniform(0.5, 2, (11, 11)))
        width = 1e-10
        u, v = 0.5 + width * 0.5, 0.49
        expected = s.derivatives(u, v)
        s.edit_segment("u", 0.5 + width, 0.25, 0.75)
        for ref, scalar, batch in zip(expected, s.derivatives(u, v), s.derivatives([u, 0.8], v)):
            assert_allclose(scalar, ref, rtol=0, atol=5e-11)
            assert_allclose(batch[0], ref, rtol=0, atol=5e-11)

    def test_sparse_cross_axes_and_local_cache_invalidation(self):
        s = panel()
        uv = np.random.default_rng(143).random((2, 270))
        original = s.point(*uv)
        # Two disjoint clusters produce many more Cartesian intervals than cells.
        for x in np.linspace(0.25, 0.375, 16)[1:-1]:
            s.edit_segment("u", x, 0, 0.125)
            s.edit_segment("v", x, 0.875, 1)
        assert_allclose(s.point(*uv), original, atol=2e-14, rtol=0)
        u, v = 0.311, 0.052
        active = s.basis(u, v)
        k = max(active, key=active.get)
        before = s.point(u, v)
        s.set_control_point(k, s.control_points[k] + [0, 0, 0.07])
        assert_allclose(s.point(u, v), before + [0, 0, 0.07 * active[k]], atol=2e-14)

    def test_validation_and_stale_edits(self):
        s = panel()
        with self.assertRaisesRegex(RefinementError, "too short"):
            s.plan_segment("u", 0.5625, 0.375, 0.5)
        with self.assertRaises(ValueError):
            s.plan_segment("u", 0.5625, 0.38, 0.5)
        plan = s.plan_segment("u", 0.5625, 0.375, 0.5, extend=True)
        self.assertTrue(plan.created)
        s.set_weight(2, 2)
        with self.assertRaisesRegex(ValueError, "stale"):
            plan.apply()
        for uv in [(-0.01, 0), (0, 1.01), (np.nan, 0.2)]:
            with self.assertRaises(ValueError):
                s.point(*uv)
        for args in [("w", 0.5, 0, 1), ("u", 0, 0, 1), ("u", 0.25, 0.5, 0.4)]:
            with self.assertRaises(ValueError):
                s.edit_segment(*args)
        with self.assertRaises(ValueError):
            s.set_weight(0, 0)
        with self.assertRaises(ValueError):
            s.point(0.5, 0.5, side="x")
        with self.assertRaises(ValueError):
            SplinePanel(np.zeros((4, 4, 3)), knots=([0] * 8, [0] * 4 + [1] * 4))
        flat = SplinePanel(np.zeros((4, 4, 3)))
        with self.assertRaisesRegex(ValueError, "normal"):
            flat.normal(0.5, 0.5)
