"""Numerical distance intervals over the union of retained spline regions."""

import unittest

import numpy as np
from numpy.polynomial import Polynomial
from numpy.testing import assert_allclose, assert_array_equal

from mesh_surf import (
    BoundedProjection,
    SplinePanel,
    TrimmedSurface,
    assemble_shell,
    classify_solid,
    intersection_graph,
    project_trimmed,
    project_trimmed_bounded,
    query_solid,
    synchronize_trims,
)

if __package__:
    from .test_g2 import cube
    from .test_isolation import graph
    from .test_spatial import bowl, plane, sheet
    from .test_sync import views
    from .test_tracing import strip
    from .test_trim import partition, whole
else:
    from test_g2 import cube
    from test_isolation import graph
    from test_spatial import bowl, plane, sheet
    from test_sync import views
    from test_tracing import strip
    from test_trim import partition, whole


def wave():
    return whole(graph(lambda u, v: 16 * (u - 0.15) * (u - 0.5) * (u - 0.85), 3))


def minimum(x, y, z):
    # The y coordinate is free. Enumerate endpoints and every real
    # stationary point on the cubic section at this y.
    f = 16 * Polynomial.fromroots([0.15, 0.5, 0.85])
    roots = (Polynomial([-x, 1]) + (f - z) * f.deriv()).roots()
    u = np.r_[0.0, 1.0, roots.real[(abs(roots.imag) < 1e-10) & (roots.real > 0) & (roots.real < 1)]]
    return np.hypot(u - x, f(u) - z).min()


class BoundedProjectionTests(unittest.TestCase):
    def check(self, faces, points, *, exact=None, **options):
        r = project_trimmed_bounded(faces, points, **options)
        self.assertIsInstance(r, BoundedProjection)
        shape = np.shape(points)[:-1]
        for key, a in vars(r).items():
            extra = {"closest": (3,), "uv": (2,)}.get(key, ())
            self.assertEqual(a.shape, shape + extra)
            self.assertFalse(a.flags.writeable)
        self.assertTrue((r.lower_bound >= 0).all())
        self.assertTrue((r.lower_bound <= r.distance).all())
        self.assertTrue((r.distance <= r.upper_bound).all())
        self.assertTrue((r.splits <= options.get("max_splits", 256)).all())
        self.assertTrue((r.depth <= options.get("max_depth", 24)).all())
        assert_array_equal(r.gap, r.upper_bound - r.lower_bound)
        assert_array_equal(r.resolved, r.reason == "tolerance")
        assert_array_equal(r.resolved, r.gap <= options.get("distance_tolerance", 1e-6))
        assert_array_equal(r.converged, r.residual <= options.get("tolerance", 1e-10))
        assert_allclose(r.distance, np.hypot.reduce(points - r.closest, axis=-1), atol=1e-14)
        if exact is not None:
            self.assertTrue((r.lower_bound <= exact).all())
            self.assertTrue((r.upper_bound >= exact).all())
        faces = (faces,) if isinstance(faces, TrimmedSurface) else faces
        for i in np.unique(r.sources):
            for chart in np.unique(r.charts[r.sources == i]):
                mask = (r.sources == i) & (r.charts == chart)
                args = () if chart == -1 else (int(chart),)
                used = (*args, *r.uv[mask].T)
                assert_allclose(faces[i].point(*used), r.closest[mask], atol=2e-14)
                assert_array_equal(r.on_boundary[mask], faces[i].on_boundary(*used))
        return r

    def test_convex_plane_and_empty_batches(self):
        face = whole(plane())
        self.check(face, np.empty((2, 0, 3)))
        x = np.array([0.21, 0.18, 1.5])
        r = self.check(face, x, exact=1.5, max_splits=0)
        self.assertTrue(r.resolved)
        self.assertEqual(r.splits, 0)
        r = self.check(
            face, np.array([[0.0, 0.0, 0.0], [-0.1, -0.2, 0.0], [1.0, 1.0, 0.2]]), max_depth=0
        )
        self.assertTrue(r.on_boundary.all())
        self.assertTrue(r.resolved.all())

    def test_local_stationarity_does_not_close_global_gap(self):
        face = wave()
        q = np.array([0.96, 0.54, 0.38])
        exact = minimum(*q)
        r = self.check(face, q, exact=exact, max_splits=0)
        self.assertTrue(r.converged)
        self.assertFalse(r.resolved)
        self.assertEqual(r.reason, "split_limit")
        self.assertGreater(r.distance, 0.5)
        self.assertEqual(r.splits, 0)
        r = self.check(face, q, exact=exact, distance_tolerance=1e-8)
        self.assertTrue(r.resolved)
        self.assertLess(r.distance, 0.04)
        self.assertGreater(r.uv[0], 0.9)
        self.assertTrue(r.converged)

    def test_budget_traces_nest_around_polynomial_reference(self):
        face = wave()
        q = np.random.default_rng(2027).uniform([0, 0, -0.5], [1, 1, 0.5], (9, 3))
        exact = np.array([minimum(*p) for p in q])
        low, high = 0.0, np.inf
        for limit in (0, 1, 3, 8, 32, 128):
            r = self.check(face, q, exact=exact, max_splits=limit, distance_tolerance=1e-7)
            self.assertTrue((r.lower_bound >= low).all())
            self.assertTrue((r.upper_bound <= high).all())
            assert_array_equal(r.splits[~r.resolved], limit)
            low, high = r.lower_bound, r.upper_bound
        self.assertTrue(r.resolved.all())

    def test_depth_and_numerical_limits(self):
        q = np.array([0.96, 0.54, 0.38])
        for depth in (0, 2):
            r = self.check(wave(), q, exact=minimum(*q), max_depth=depth)
            self.assertEqual(r.depth, depth)
            self.assertEqual(r.reason, "depth_limit")
            self.assertFalse(r.resolved)
        r = self.check(whole(plane()), [0.4, 0.2, 0.1], exact=0.1, distance_tolerance=1e-19)
        self.assertEqual(r.reason, "precision_limit")
        self.assertFalse(r.resolved)

    def test_distance_can_resolve_without_local_convergence(self):
        r = self.check(
            whole(plane()), [0.1, 0.4, 0.3], exact=0.3, max_iterations=0, distance_tolerance=1e-4
        )
        self.assertTrue(r.resolved)
        self.assertFalse(r.converged)
        self.assertEqual(r.iterations, 0)
        self.assertGreater(r.splits, 0)

    def test_disjoint_sources_can_replace_initial_winner(self):
        # A flat sheet initially beats the spurious local minimum. The global
        # search still has to visit the farther-looking cubic.
        q = np.array([0.96, 0.54, 0.38])
        faces = (whole(plane((0, 0, 0.2))), wave())
        init = self.check(faces, q, exact=minimum(*q), max_splits=0)
        self.assertEqual(init.sources, 0)
        r = self.check(faces, q, exact=minimum(*q))
        self.assertTrue(r.resolved)
        self.assertEqual(r.sources, 1)
        self.assertFalse(r.on_boundary)

    def test_holed_trim_excludes_plane_foot(self):
        s = plane()
        report = partition(s, bowl(-0.04))
        v = TrimmedSurface(s, report, keep=report.locate(0, 0))
        ring = np.array(v.regions[0].pieces[0].holes[0])
        x = np.array([[0.33, 0.67, 0.13], [0.36, 0.64, 0.14], [0.36, 0.71, 0.0]])
        edge = np.diff(ring, axis=0)
        delta = x[:, None, :2] - ring[:-1]
        t = np.clip((delta * edge).sum(axis=2) / (edge**2).sum(axis=1), 0, 1)
        d = np.linalg.norm(delta - t[:, :, None] * edge, axis=2).min(axis=1)
        r = self.check(v, x, exact=np.hypot(d, x[:, 2]), max_splits=0)
        self.assertTrue(r.on_boundary.all())
        self.assertTrue(r.resolved.all())

    def test_rational_quarter_cylinder_and_nonunique_axis(self):
        s = SplinePanel(
            [[[x, y, z] for z in (0, 3)] for x, y in ((2, 0), (2, 2), (0, 2))],
            weights=np.repeat([[1], [np.sqrt(0.5)], [1]], 2, axis=1),
            degree=(2, 1),
        )
        p = np.array([[0, 0, 1.2], [0.4, 0.4, 2], [1, 1, 0.8], [3, 4, 0.5]])
        r = self.check(whole(s), p, exact=abs(np.hypot(*p[:, :2].T) - 2), distance_tolerance=1e-8)
        self.assertEqual(r.splits[0], 0)
        self.assertTrue(r.resolved.all())

    def test_batched_per_point_budget_and_strided_input(self):
        face = wave()
        q = np.array([[0.96, 0.54, 0.38], [0.5, 0.5, 0.0], [0.3, 0.21, 0.1]])
        ids = (np.arange(42) % 3).reshape(6, 7).T
        p = q[ids.T].transpose(1, 0, 2)
        r = self.check(face, p, max_splits=4)
        single = self.check(face, q, max_splits=4)
        self.assertTrue(r.resolved.any() and not r.resolved.all())
        # Batched spline evaluation can change the last bits of a dot product.
        for key in ("lower_bound", "upper_bound", "distance"):
            assert_allclose(getattr(r, key), getattr(single, key)[ids], atol=2e-14, rtol=0)
        for key in ("splits", "reason", "resolved"):
            assert_array_equal(getattr(r, key), getattr(single, key)[ids])

    def test_seeded_trim_and_lid(self):
        a, b = bowl(-0.04), plane()
        initial = views(a, b, intersection_graph(a, b), (0.33, 0.67), (0.33, 0.67))
        pair = synchronize_trims(*initial, chord_tolerance=0.004)
        solid = classify_solid(assemble_shell(pair))
        uv = np.array([[0.31, 0.55], [0.42, 0.71]])
        foot = a.point(*uv.T)
        q = np.vstack((foot - 0.025 * a.normal(*uv.T), [0.33, 0.67, 0.12]))
        seed = query_solid(solid, q)
        r = self.check(pair.views, q, seed=seed, exact=np.array([0.025, 0.025, 0.12]))
        self.assertTrue(r.resolved.all())
        assert_array_equal(r.sources, [0, 0, 1])
        with self.assertRaisesRegex(ValueError, "seed"):
            project_trimmed_bounded(pair.views, q[:1], seed=seed)

    def test_edited_detail_and_crease_bounds(self):
        s = sheet()
        handle = s.insert_face_point(0)
        s.set_control_point(handle, s.control_points[handle] + [0, 0, 0.9])
        v = whole(s)
        q = np.array([[0.39, 0.32, 0.22], [0.54, 0.55, 0.19]])
        reference = project_trimmed(v, q, depth=2).distance
        r = self.check(v, q, exact=reference, distance_tolerance=1e-6)
        self.assertTrue(r.resolved.all())
        s = strip()
        handle = s.set_crease(2, 3)
        s.set_control_point(handle, s.control_points[handle] + [0, 0, 0.3])
        peak = s.point(0, 1, 0.5)
        r = self.check(whole(s), peak + [0, 0, 0.12], exact=0.12)
        self.assertTrue(r.resolved)
        self.assertFalse(r.on_boundary)

    def test_weighted_cage_reproduces_normal_offsets(self):
        s = cube()
        uv = (0.36, 0.29)
        x = np.array([s.point(i, *uv) for i in range(6)])
        n = np.array([s.normal(i, *uv) for i in range(6)])
        r = self.check(whole(s), x + 0.002 * n, exact=0.002)
        self.assertTrue(r.resolved.all())
        assert_array_equal(r.charts, np.arange(6))

    def test_bad_limits_points_and_stale_trim(self):
        s = plane()
        v = whole(s)
        for options in (
            {"max_splits": -1},
            {"max_depth": 1.5},
            {"distance_tolerance": 0},
            {"distance_tolerance": np.inf},
            {"max_iterations": -1},
            {"tolerance": np.nan},
        ):
            with self.assertRaises(ValueError):
                project_trimmed_bounded(v, [0.1, 0.1, 0.1], **options)
        with self.assertRaises(ValueError):
            project_trimmed_bounded(v, [np.nan, 0, 0])
        with self.assertRaises(TypeError):
            project_trimmed_bounded(s, [0.1, 0.2, 0.3])
        s.set_weight(1, 1.2)
        with self.assertRaisesRegex(ValueError, "stale"):
            project_trimmed_bounded(v, [0.2, 0.1, 0.3])
