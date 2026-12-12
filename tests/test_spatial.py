"""Spatial enclosures, contact witnesses and topology-aware self queries."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from mesh_surf import SplineMesh, SplinePanel, intersections, spatial_bounds


def plane(origin=(0, 0, 0), a=(1, 0, 0), b=(0, 1, 0)):
    p = np.asarray(origin)
    return SplinePanel(
        [[p + i * np.asarray(a) + j * np.asarray(b) for j in (0, 1)] for i in (0, 1)], degree=1
    )


def bowl(gap):
    def square(x):
        return x * x, x * x - x, (1 - x) ** 2

    return SplinePanel(
        [
            [[i / 2, j / 2, x + y + gap] for j, y in enumerate(square(0.67))]
            for i, x in enumerate(square(0.33))
        ],
        degree=2,
    )


def sheet():
    return SplineMesh([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [(0, 1, 2, 3)])


def mixed():
    return SplineMesh(
        [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0.7)],
        [(0, 1, 2, 3), (1, 4, 2)],
        corner_rule="g2",
    )


def site_point(s, site):
    args = () if site.chart is None else (site.chart,)
    return s.point(*args, *site.uv)


class SpatialTests(unittest.TestCase):
    def verify_boxes(self, s, boxes):
        for box in boxes:
            a, b, c, d = box.bounds
            u, v = np.meshgrid(np.linspace(a, b, 7), np.linspace(c, d, 7))
            args = () if box.chart is None else (box.chart,)
            p = s.point(*args, u, v)
            self.assertTrue(np.all(p >= box.lower), box)
            self.assertTrue(np.all(p <= box.upper), box)

    def verify_contacts(self, report, s, t, tolerance=1e-8):
        self.assertFalse(report.clear)
        self.assertTrue(report.contacts)
        for hit in report.contacts:
            p = site_point(s, hit.first)
            q = site_point(t, hit.second)
            assert_allclose(p, hit.first.point, atol=1e-14, rtol=0)
            assert_allclose(q, hit.second.point, atol=1e-14, rtol=0)
            self.assertLessEqual(np.linalg.norm(p - q), tolerance)
            self.assertAlmostEqual(np.linalg.norm(p - q), hit.distance, places=14)

    def test_panel_bounds_and_weight_edit(self):
        p = SplinePanel(
            [[[x, y, z] for z in (0, 3)] for x, y in ((2, 0), (2, 2), (0, 2))],
            weights=np.repeat([[1], [np.sqrt(0.5)], [1]], 2, axis=1),
            degree=(2, 1),
        )
        before = spatial_bounds(p)
        self.assertEqual(len(before), 1)
        self.assertIsNone(before[0].chart)
        self.verify_boxes(p, spatial_bounds(p, depth=2))
        p.set_control_point(2, [5, 2, 0])
        p.set_weight(2, 1.2)
        after = spatial_bounds(p)
        self.assertLess(before[0].upper[0], 2.01)
        self.assertGreater(after[0].upper[0], 4.99)
        self.verify_boxes(p, spatial_bounds(p, depth=1))

    def test_nonuniform_narrow_translated_knots(self):
        # The rounded midpoint of five ulps is not the mathematical midpoint.
        a = 1e6
        b = a + 5 * np.spacing(a)
        p = SplinePanel(
            [[[x, y, 0] for y in (0, 1)] for x in (0, 1, 2)],
            degree=1,
            knots=([a, a, b, a + 1, a + 1], [-3, -3, 2, 2]),
        )
        self.verify_boxes(p, spatial_bounds(p, depth=2))

    def test_edited_rational_spoke_crease_and_limited_charts(self):
        s = mixed()
        for h in (s.insert_edge_point(1, 2), s.insert_face_point(1), s.set_crease(1, 2)):
            s.set_control_point(h, s.control_points[h] + [0.1, 0, 0.2])
            s.set_weight(h, 0.78)
        boxes = spatial_bounds(s, charts=s.charts(1), depth=1)
        self.assertEqual({box.chart for box in boxes}, set(s.charts(1)))
        self.verify_boxes(s, boxes)

    def test_transverse_boundary_and_coincident(self):
        p = plane()
        for q in (
            plane((0.2, 0.1, -0.7), (0, 1, 0), (0, 0, 1)),
            plane((1, 0.21, 0.81), (0, 0.1, 0), (0, 0, -1)),
            plane(),
        ):
            self.verify_contacts(intersections(p, q), p, q)
        self.assertTrue(intersections(p).clear)

    def test_oblique_rejection_and_tolerance(self):
        a, b = plane(b=(0, 1, 1)), plane((0, 0, 0.01), b=(0, 1, 1))
        r = intersections(a, b, max_depth=0)
        self.assertEqual(r.pairs_checked, 1)
        self.assertTrue(r.clear)
        p, q = plane(), plane((0, 0, 0.0001))
        self.assertTrue(intersections(p, q, tolerance=1e-5).clear)
        self.verify_contacts(intersections(p, q, tolerance=0.0002), p, q, 0.0002)

    def test_tangent_and_close_miss(self):
        p, q = plane(), bowl(0.0)
        r = intersections(p, q, tolerance=1e-11)
        self.verify_contacts(r, p, q, 1e-11)
        assert_allclose(r.contacts[0].first.uv, [0.33, 0.67], atol=4e-6)
        near = bowl(0.01)
        r = intersections(p, near, max_depth=0)
        self.assertFalse(r.clear)
        self.assertFalse(r.contacts)
        self.assertEqual(len(r.unresolved), 1)
        self.assertTrue(intersections(p, near).clear)

    def test_local_regular_but_globally_crossing(self):
        # X=(t^2,v,t(t^2-1/16)), with t=u-1/2. Two distinct sites
        # on a single polynomial cell meet along an interior line.
        curve = zip((0.25, -1 / 12, -1 / 12, 0.25), (-3 / 32, 13 / 96, -13 / 96, 3 / 32))
        s = SplinePanel([[[x, y, z] for y in (0, 1)] for x, z in curve], degree=(3, 1))
        self.assertTrue(s.check_region().clear)
        r = intersections(s, max_depth=3)
        self.verify_contacts(r, s, s)
        self.assertFalse(r.unresolved)
        for hit in r.contacts:
            assert_allclose(sorted([hit.first.uv[0], hit.second.uv[0]]), [0.25, 0.75], atol=2e-7)

    def test_real_overlap_on_adjacent_charts(self):
        s = SplineMesh(
            [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0), (2, 1, 0)],
            [(0, 1, 2, 3), (1, 4, 5, 2)],
        )
        self.assertTrue(intersections(s).clear)
        s.set_control_point(4, [0.2, 0, 0])
        s.set_control_point(5, [0.2, 1, 0])
        r = intersections(s, first_charts=[1], second_charts=[0], max_depth=1)
        self.verify_contacts(r, s, s)
        for hit in r.contacts:
            self.assertEqual((hit.first.chart, hit.second.chart), (1, 0))
            self.assertTrue(hit.first.uv[0] > 0 or hit.second.uv[0] < 1)

    def test_regular_joins_are_not_contacts(self):
        s = mixed()
        self.assertTrue(intersections(s).clear)
        self.assertTrue(intersections(s, s, first_charts=s.charts(1)).clear)
        u, v = np.meshgrid(np.arange(11), np.arange(11), indexing="ij")
        p = SplinePanel(np.stack((u, v, u * 0), axis=-1))
        p.plan_insertion(0.5625, 0.49, axis="u").apply()
        self.assertTrue(intersections(p).clear)

    def test_seventh_nested_edit(self):
        s = sheet()
        q = plane((0, 0, 0.015))
        for _ in range(7):
            h = s.insert_vertex_point(0)
        self.assertTrue(intersections(s, q).clear)
        s.set_control_point(h, [0, 0, 0.1])
        r = intersections(s, q)
        self.verify_contacts(r, s, q)
        self.assertLess(max(r.contacts[0].first.uv), 0.25 * 4**-6)
        self.verify_boxes(s, spatial_bounds(s))

    def test_lr_edit_uses_current_correction_nets(self):
        p, q = sheet(), plane((0, 0, 0.02))
        edit = p.insert_segment(0, "u", 0.53125, 0.375, 0.625, continuity=0)
        self.assertTrue(intersections(p, q).clear)
        w = p.basis(0, 0.53125, 0.5)
        h = max(edit.created, key=lambda i: w.get(i, 0))
        p.set_control_point(h, p.control_points[h] + [0, 0, 0.5])
        p.set_weight(h, 1.02)
        self.verify_boxes(p, spatial_bounds(p))
        self.verify_contacts(intersections(p, q), p, q)

    def test_budget_and_validation(self):
        s = sheet()
        r = intersections(s, max_pairs=1)
        self.assertTrue(r.truncated)
        self.assertFalse(r.clear)
        self.assertEqual(r.pairs_checked, 1)
        for kwargs in (
            {"tolerance": -1},
            {"tolerance": np.nan},
            {"max_depth": -1},
            {"max_pairs": 1.5},
            {"first_charts": []},
            {"second_charts": [100]},
        ):
            with self.assertRaises(ValueError):
                intersections(s, **kwargs)
        with self.assertRaises(TypeError):
            spatial_bounds(plane(), charts=[0])
        with self.assertRaises(TypeError):
            intersections("other")
