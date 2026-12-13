"""Projection precision for small model features at large world offsets."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from mesh_surf import (
    SplineMesh,
    SplinePanel,
    TrimmedSurface,
    project_trimmed,
    project_trimmed_bounded,
    spatial_bounds,
)

if __package__:
    from .test_spatial import plane
    from .test_trim import partition, whole
else:
    from test_spatial import plane
    from test_trim import partition, whole


class ProjectionPrecisionTests(unittest.TestCase):
    def test_positive_distance_when_world_point_rounds_to_query(self):
        origin = np.full(3, 2.0**40)
        unit = np.spacing(origin[0])
        net = origin + unit * np.array([[[x, y, x / 2] for y in (0, 16)] for x in (0, 16)])
        query = origin + unit * np.array([5, 8, 3])
        # The foot (5.2, 8, 2.6) in units of the world spacing rounds to
        # (5, 8, 3). Changing the weights only reparameterizes this plane.
        exact = unit / np.sqrt(5)
        for weight in (1.0, 1e-3, 1e6):
            view = whole(SplinePanel(net, weights=[[1, 1], [weight, weight]], degree=1))
            hit = project_trimmed_bounded(view, query, distance_tolerance=1e-12, tolerance=1e-14)
            self.assertTrue(hit.resolved)
            self.assertGreater(hit.lower_bound, 0)
            self.assertLessEqual(hit.lower_bound, exact)
            self.assertGreaterEqual(hit.upper_bound, exact)
            for r in (hit, project_trimmed(view, query, tolerance=1e-14)):
                self.assertTrue(r.converged)
                assert_array_equal(r.closest, query)
                assert_allclose(r.distance, exact, rtol=2e-14)
                assert_allclose(r.uv, [5.2 / (5.2 + 10.8 * weight), 0.5], atol=1e-12, rtol=0)

    def test_precision_floor_still_covers_source_scale(self):
        origin = np.full(3, 2.0**32)
        r = project_trimmed_bounded(whole(plane(origin)), origin, distance_tolerance=1e-18)
        self.assertEqual(r.reason, "precision_limit")
        self.assertLess(r.gap, 1e-12)
        self.assertGreater(r.gap, 1e-18)

    def test_strided_batches_on_opposite_sides_of_world(self):
        shift = np.array([2.0**39, -(2.0**38), 2.0**37])
        origins = np.stack((shift, -shift))
        faces = tuple(whole(plane(o, a=(1, 0, 0.5))) for o in origins)
        ids = (np.arange(42) % 2).reshape(7, 6)
        p = (origins[ids] + [0.375, 0.5, 0.25]).transpose(1, 0, 2)
        for views in (faces, faces[::-1]):
            hit = project_trimmed_bounded(views, p, distance_tolerance=1e-11, max_splits=0)
            self.assertTrue(hit.resolved.all())
            for r in (hit, project_trimmed(views, p)):
                self.assertTrue(r.converged.all())
                assert_array_equal(r.sources, ids.T if views is faces else 1 - ids.T)
                assert_array_equal(r.closest, origins[ids.T] + [0.4, 0.5, 0.2])
                assert_allclose(r.distance, 0.125 / np.sqrt(5), atol=2e-16, rtol=0)

    def test_unrelated_huge_source_does_not_set_winner_precision(self):
        big = plane((0, 0, 1e10), a=(1e12, 0, 0), b=(0, 1e12, 0))
        faces = (whole(big), whole(plane()))
        r = project_trimmed_bounded(faces, [0.5, 0.25, 0.125], distance_tolerance=1e-11)
        self.assertEqual(r.sources, 1)
        self.assertTrue(r.resolved)
        self.assertEqual(r.distance, 0.125)

    def test_search_switches_frames_after_initial_projection(self):
        origin = np.array([2.0**38, -(2.0**38), 2.0**38])
        heights = [-1.02, 2.326666666666667, -2.326666666666667, 1.02]
        net = np.array([[[i / 3, y, z] for y in (0, 1)] for i, z in enumerate(heights)])
        curve = whole(SplinePanel(origin + net, degree=(3, 1)))
        faces = (whole(plane(origin + [0, 0, 0.2])), curve)
        p = origin + [0.96, 0.54, 0.38]
        first = project_trimmed_bounded(faces, p, max_splits=0)
        self.assertEqual(first.sources, 0)
        self.assertFalse(first.resolved)
        hit = project_trimmed_bounded(faces, p, distance_tolerance=1e-9)
        self.assertTrue(hit.converged and hit.resolved)
        self.assertEqual(hit.sources, 1)
        self.assertGreater(hit.splits, 0)
        self.assertLess(hit.distance, 0.04)
        assert_array_equal(hit.closest, curve.point(*hit.uv))
        centered = whole(SplinePanel((origin + net) - origin, degree=(3, 1)))
        local = project_trimmed_bounded(centered, p - origin, distance_tolerance=1e-9)
        assert_allclose(hit.distance, local.distance, atol=1e-14, rtol=0)
        self.assertLessEqual(hit.lower_bound, local.distance)
        self.assertGreaterEqual(hit.upper_bound, local.distance)

    def test_translated_cut_and_boundary_stationarity(self):
        origin = np.array([2.0**32, -(2.0**32), 2.0**32])
        surface = plane(origin)
        cutter = plane(origin + [0.5, 0, -0.5], a=(0, 1, 0), b=(0, 0, 1))
        report = partition(surface, cutter)
        view = TrimmedSurface(surface, report, keep=report.locate(0, 0))
        p = origin + [0.75, 0.3125, 0.125]
        hit = project_trimmed_bounded(view, p, distance_tolerance=1e-11)
        self.assertTrue(hit.resolved)
        for r in (hit, project_trimmed(view, p)):
            self.assertTrue(r.on_boundary and r.converged)
            assert_allclose(r.distance, np.hypot(0.25, 0.125), rtol=1e-14)
            assert_allclose(r.uv, [0.5, 0.3125], atol=1e-14, rtol=0)

    def test_edited_mixed_cage_uses_local_detail_bounds(self):
        def project(origin):
            net = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0.5)])
            cage = SplineMesh(origin + net, [(0, 1, 2, 3), (1, 4, 2)], corner_rule="g2")
            handle = cage.insert_face_point(1)
            cage.set_control_point(handle, origin + [1.375, 0.375, 0.375])
            view = whole(cage)
            boxes = spatial_bounds(cage)
            p = origin + np.array([[0.375, 0.375, 0.25], [1.375, 0.25, 0.625]])
            r = project_trimmed_bounded(view, p, distance_tolerance=1e-7)
            self.assertTrue(r.resolved.all() and r.converged.all())
            self.assertNotEqual(r.charts[0], r.charts[1])
            self.assertEqual(spatial_bounds(cage), boxes)
            for chart, uv, xyz in zip(r.charts, r.uv, r.closest, strict=True):
                assert_allclose(cage.point(chart, *uv), xyz, atol=1e-14, rtol=0)
            return r

        local = project(np.zeros(3))
        translated = project(np.full(3, 2.0**28))
        for name in ("distance", "uv", "residual", "lower_bound", "upper_bound"):
            assert_allclose(getattr(translated, name), getattr(local, name), atol=1e-14, rtol=0)
        assert_array_equal(translated.splits, local.splits)
