"""Constrained projection on the original rational surfaces of trimmed faces."""

import unittest
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from mesh_surf import (
    SplinePanel,
    TrimmedSurface,
    assemble_shell,
    check_shell,
    classify_solid,
    intersection_graph,
    project_trimmed,
    query_solid,
    synchronize_trims,
)

if __package__:
    from .test_g2 import cube
    from .test_isolation import graph
    from .test_shell import OUTWARD, TETRA
    from .test_spatial import bowl, plane, sheet
    from .test_sync import views
    from .test_tracing import cut, strip
    from .test_trim import partition, whole
else:
    from test_g2 import cube
    from test_isolation import graph
    from test_shell import OUTWARD, TETRA
    from test_spatial import bowl, plane, sheet
    from test_sync import views
    from test_tracing import cut, strip
    from test_trim import partition, whole


class ProjectionTests(unittest.TestCase):
    def checked(self, faces, points, **options):
        r = project_trimmed(faces, points, **options)
        shape = np.shape(points)[:-1]
        self.assertEqual(r.closest.shape, shape + (3,))
        self.assertEqual(r.uv.shape, shape + (2,))
        for key, field in vars(r).items():
            self.assertFalse(field.flags.writeable)
            if key not in ("closest", "uv"):
                self.assertEqual(field.shape, shape)
        self.assertTrue(r.converged.all(), r)
        self.assertTrue((r.residual <= options.get("tolerance", 1e-10)).all())
        assert_allclose(r.distance, np.hypot.reduce(r.closest - points, axis=-1), atol=1e-15)
        sources = (faces,) if isinstance(faces, TrimmedSurface) else faces
        for i in np.unique(r.sources):
            view = sources[i]
            for chart in np.unique(r.charts[r.sources == i]):
                mask = (r.sources == i) & (r.charts == chart)
                args = () if chart == -1 else (int(chart),)
                uv = r.uv[mask].T
                assert_allclose(view.point(*args, *uv), r.closest[mask], atol=2e-14)
                assert_array_equal(view.on_boundary(*args, *uv), r.on_boundary[mask])
                self.assertTrue(np.isin(r.regions[mask], view._keep).all())
        return r

    def test_plane_batch_grid_edge_and_corner(self):
        v = whole(plane())
        points = np.array([[[0.13, 0.52, 0.3], [-0.2, 0.25, 0.4]], [[1.1, 2, 0], [0.5, 0.5, 0]]])
        r = self.checked(v, points.transpose(1, 0, 2))
        assert_allclose(r.uv, np.clip(points.transpose(1, 0, 2)[..., :2], 0, 1), atol=1e-15)
        assert_array_equal(r.on_boundary, [[False, True], [True, False]])
        assert_array_equal(r.charts, -1)
        self.checked(v, np.empty((2, 0, 3)))
        r = self.checked(v, [0.21, 0.3, 1])
        self.assertEqual(r.distance, 1)
        self.assertFalse(r.on_boundary)

    def test_plane_does_not_fill_excluded_hole(self):
        s = plane()
        report = partition(s, bowl(-0.04))
        face = TrimmedSurface(s, report, keep=report.locate(0, 0))
        ring = np.array(face.regions[0].pieces[0].holes[0])
        # Reference is the closest point over every polygon segment.
        rng = np.random.default_rng(257)
        xy = rng.uniform(-0.09, 0.09, (60, 2)) + [0.33, 0.67]
        edge = np.diff(ring, axis=0)
        t = ((xy[:, None] - ring[:-1]) * edge).sum(axis=2) / (edge**2).sum(axis=1)
        sites = ring[:-1] + np.clip(t, 0, 1)[:, :, None] * edge
        best = np.linalg.norm(sites - xy[:, None], axis=2).argmin(axis=1)
        r = self.checked(face, np.column_stack((xy, np.full(len(xy), 0.3))))
        self.assertTrue(r.on_boundary.all())
        assert_allclose(r.uv, sites[np.arange(len(xy)), best], atol=1e-13, rtol=0)

    def test_retained_regions_and_trim_corners(self):
        s = plane()
        report = partition(s, cut(0.4))
        (lower,) = report.locate(0.25, 0.25)
        (upper,) = report.locate(0.25, 0.75)
        points = [[0.25, 0.7, 0.2], [-0.3, 0.55, 0.1], [0.4, 0.1, 0]]
        v = TrimmedSurface(s, report, keep=lower)
        r = self.checked(v, points)
        assert_allclose(r.uv, [[0.25, 0.4], [0, 0.4], [0.4, 0.1]], atol=1e-12)
        assert_array_equal(r.on_boundary, [True, True, False])
        both = TrimmedSurface(s, report, keep=[upper, lower])
        assert_array_equal(self.checked(both, points).regions, [upper, upper, lower])

    def test_rational_cylinder_and_both_natural_boundaries(self):
        s = SplinePanel(
            [[[x, y, z] for z in (0, 3)] for x, y in ((2, 0), (2, 2), (0, 2))],
            weights=np.repeat([[1], [np.sqrt(0.5)], [1]], 2, axis=1),
            degree=(2, 1),
        )
        v = whole(s)
        p = np.array([[3, 4, 1], [3, 4, 8], [3, 4, -0.5], [-1, 3, 1.4], [0.3, 0.4, 2]])
        r = self.checked(v, p, tolerance=1e-12)
        assert_allclose(
            r.closest,
            [[1.2, 1.6, 1], [1.2, 1.6, 3], [1.2, 1.6, 0], [0, 2, 1.4], [1.2, 1.6, 2]],
            atol=5e-12,
            rtol=0,
        )
        assert_array_equal(r.on_boundary, [False, True, True, True, False])

    def test_one_sided_internal_knot_and_nonunit_domain(self):
        s = SplinePanel(
            [[[x, y, z] for y in (0, 1)] for x, z in ((0, 0), (0.5, 0.5), (1, 0))],
            weights=[[1, 1], [2, 2], [1, 1]],
            degree=1,
            knots=([-2, -2, 1, 4, 4], [4, 4, 4.001, 4.001]),
        )
        r = self.checked(
            whole(s), [[0.5, 0.5, 1], [0.3, 0.37, 0.7], [0.4, 0.25, 0.1], [0.6, 0.25, 0.1]]
        )
        assert_array_equal(r.on_boundary, False)
        assert_allclose(r.uv, [[1, 4.0005], [1, 4.00037], [-1, 4.00025], [3, 4.00025]], atol=1e-10)
        assert_allclose(r.closest[:2], [[0.5, 0.5, 0.5], [0.5, 0.37, 0.5]], atol=1e-12)

    def test_shared_chart_edge_and_creased_banks(self):
        s = strip()
        p = [[1, 0.5, 0.4], [0.7, 0.5, 0.01], [1.3, 0.5, 0.01]]
        r = self.checked(whole(s), p)
        assert_array_equal(r.on_boundary, False)
        assert_array_equal(r.charts[1:], [0, 1])
        handle = s.set_crease(2, 3)
        s.set_control_point(handle, s.control_points[handle] + [0, 0, 0.3])
        v = whole(s)
        r = self.checked(v, [[1, 0.5, 0.8], [0.99, 0.5, 0.01], [1.01, 0.5, 0.01]])
        assert_array_equal(r.charts[1:], [0, 1])
        assert_allclose(r.closest[0], s.point(0, 1, 0.5), atol=1e-14)
        self.assertFalse(r.on_boundary.any())
        assert_allclose(r.distance[1], r.distance[2], atol=1e-13)

    def test_weighted_g2_cage_normal_offsets_and_reordered_sources(self):
        s = cube()
        face = whole(s)
        uv = (0.36, 0.29)
        x = np.array([s.point(i, *uv) for i in range(6)])
        normals = np.array([s.normal(i, *uv) for i in range(6)])
        r = self.checked([whole(plane((0, 0, -1))), face], x + 0.002 * normals, tolerance=1e-12)
        assert_array_equal(r.sources, 1)
        assert_array_equal(r.charts, np.arange(6))
        assert_allclose(r.closest, x, atol=2e-12, rtol=0)

    def test_capped_bowl_solid_seeds_and_lid(self):
        a, b = bowl(-0.04), plane()
        center = (0.33, 0.67)
        raw = views(a, b, intersection_graph(a, b), center, center)
        pair = synchronize_trims(*raw, chord_tolerance=0.004)
        solid = classify_solid(assemble_shell(pair))
        uv = np.array([[0.3, 0.7], [0.4, 0.76], [0.32, 0.55]])
        expected = a.point(*uv.T)
        x = np.vstack((expected - 0.025 * a.normal(*uv.T), [0.33, 0.67, 0.05]))
        seed = query_solid(solid, x)
        r = self.checked(pair.views, x, seed=seed, tolerance=1e-12)
        assert_array_equal(r.sources, [0, 0, 0, 1])
        self.assertGreater(abs(seed.uv[:-1] - uv).max(), 1e-5)
        assert_allclose(r.uv[:-1], uv, rtol=0, atol=2e-12)
        assert_allclose(r.distance, [0.025, 0.025, 0.025, 0.05], atol=5e-15, rtol=0)
        start = project_trimmed(pair.views, x, seed=seed, max_iterations=0)
        assert_allclose(start.uv, seed.uv, atol=1e-13)
        self.assertFalse(start.converged.all())
        with self.assertRaisesRegex(ValueError, "seed"):
            project_trimmed(pair.views, x, seed=replace(seed, regions=seed.regions + 10))
        with self.assertRaisesRegex(ValueError, "seed"):
            project_trimmed(pair.views, x[0], seed=seed)

    def test_incident_domains_prevent_false_convergence(self):
        # This sampled corner is stationary in the left cell, with a clear
        # descent direction in the right one. Both sides must be checked.
        r = project_trimmed(whole(sheet()), [0.51, 0.5, 0.1], max_iterations=0)
        assert_allclose(r.closest, [0.5, 0.5, 0], atol=1e-14)
        self.assertFalse(r.converged)
        self.assertAlmostEqual(float(r.residual), 0.01)
        self.assertEqual(r.iterations, 0)
        r = project_trimmed(whole(strip()), [1.01, 0.5, 0.1], max_iterations=0)
        self.assertFalse(r.converged)
        self.assertAlmostEqual(float(r.residual), 0.01)

    def test_batch_split_and_ties(self):
        a, b = whole(plane()), whole(plane())
        p = np.random.default_rng(3).uniform(0.01, 0.99, (4217, 3))
        r = self.checked([a, b], p)
        assert_allclose(r.uv, p[:, :2], atol=5e-15)
        assert_array_equal(r.sources, 0)

    def test_depth_and_native_edit(self):
        s = sheet()
        handle = s.insert_face_point(0)
        s.set_control_point(handle, s.control_points[handle] + [0, 0, 0.4])
        v = whole(s)
        p = s.point(0, 0.33, 0.42)
        for depth in (0, 1, 2):
            r = self.checked(v, p, depth=depth, tolerance=1e-12)
            assert_allclose(r.closest, p, atol=2e-12, rtol=0)

    def test_competing_minima_within_one_cubic_cell(self):
        s = graph(lambda u, v: 16 * (u - 0.15) * (u - 0.5) * (u - 0.85), 3)
        v = whole(s)
        r = self.checked(v, [0.96, 0.54, 0.38])
        # The minimum near u=0.448 is farther away. Compare all stationary
        # points of the analytic section and its two boundary values.
        from numpy.polynomial import Polynomial

        z = 16 * Polynomial.fromroots([0.15, 0.5, 0.85])
        roots = (Polynomial([-0.96, 1]) + (z - 0.38) * z.deriv()).roots()
        u = np.r_[
            0.0, 1.0, roots.real[(abs(roots.imag) < 1e-10) & (roots.real > 0) & (roots.real < 1)]
        ]
        expected = np.hypot(u - 0.96, z(u) - 0.38)
        assert_allclose(r.uv, [u[expected.argmin()], 0.54], atol=2e-10, rtol=0)
        self.assertAlmostEqual(float(r.distance), expected.min(), places=12)

    def test_collapsed_frame_only_confirms_a_coincident_point(self):
        v = whole(plane(b=(0, 0, 0)))
        r = project_trimmed(v, [[0.13, 0.4, 1], [0.36, 0, 0]])
        assert_array_equal(r.converged, [False, True])
        self.assertTrue(np.isinf(r.residual[0]))
        assert_allclose(r.closest, [[0.13, 0, 0], [0.36, 0, 0]], atol=1e-14)

    def test_stale_input_and_arguments(self):
        s = plane()
        v = whole(s)
        x = [0, 0, 0]
        for val in (s, [], [v, 42]):
            with self.assertRaises(TypeError):
                project_trimmed(val, x)
        for p in ([0, 0], [1, 2, np.nan], [1j, 0, 0]):
            with self.assertRaises(ValueError):
                project_trimmed(v, p)
        for kw in (
            {"tolerance": 0},
            {"tolerance": np.inf},
            {"max_iterations": -1},
            {"depth": 5},
            {"depth": 0.3},
        ):
            with self.assertRaises(ValueError):
                project_trimmed(v, x, **kw)
        raw = query_solid(classify_solid(check_shell(TETRA, OUTWARD)), x)
        with self.assertRaisesRegex(ValueError, "UV"):
            project_trimmed(v, x, seed=raw)
        with self.assertRaises(TypeError):
            project_trimmed(v, x, seed=x)
        s.set_weight(1, 1.2)
        with self.assertRaisesRegex(ValueError, "stale"):
            project_trimmed(v, x)
