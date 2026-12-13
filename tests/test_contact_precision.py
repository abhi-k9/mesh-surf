"""Shared coordinates for spline contact, tangency and curve continuation."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from mesh_surf import (
    SplineMesh,
    SplinePanel,
    intersection_graph,
    intersections,
    singular_intersections,
    spatial_bounds,
    synchronize_trims,
    trace_intersections,
)

if __package__:
    from .test_spatial import plane, site_point
    from .test_sync import views
else:
    from test_spatial import plane, site_point
    from test_sync import views


# Integer multiples of H survive translation exactly, even at 2**40.
H = 2.0**-12
FAR = np.full(3, 2.0**40)


def panel(net, origin=FAR):
    p = np.asarray(net)
    return SplinePanel(origin + H * p, degree=(len(p) - 1, len(p[0]) - 1))


def flat(origin=FAR):
    return panel([[[x, y, 0] for y in (0, 64)] for x in (0, 64)], origin)


def bowl(gap):
    return panel(
        [
            [[32 * i, 32 * j, 4 * (x + y) + gap] for j, y in enumerate([4, -2, 1])]
            for i, x in enumerate([1, -2, 4])
        ]
    )


def circle(origin):
    return panel(
        [
            [[32 * i, 32 * j, x + y - 1] for j, y in enumerate([4, -4, 4])]
            for i, x in enumerate([4, -4, 4])
        ],
        origin,
    )


class ContactPrecisionTests(unittest.TestCase):
    def check_sites(self, hit, first, second):
        for s, site in ((first, hit.first), (second, hit.second)):
            assert_array_equal(site.point, site_point(s, site))

    def test_disjoint_small_panels_spend_no_pair_budget(self):
        for origin in (FAR, -FAR):
            a = plane(origin, (16 * H, 0, 8 * H), (0, 16 * H, 0))
            b = plane(origin - [0, 0, 32 * H], (16 * H, 0, 8 * H), (0, 16 * H, 0))
            for query in (intersections, singular_intersections):
                r = query(a, b, max_pairs=0)
                self.assertFalse(r.truncated or r.unresolved)
                self.assertEqual(r.pairs_checked, 0)
            self.assertTrue(intersections(b, a, max_pairs=0).clear)

    def test_equal_world_midpoints_do_not_imply_contact(self):
        def ramp(dz):
            return panel([[[16 * i, 16 * j, 7 * i + dz] for j in (0, 1)] for i in (0, 1)])

        first, second = ramp(0), ramp(1)
        assert_array_equal(first.point(0.5, 0.5), second.point(0.5, 0.5))
        exact = H * 16 / np.sqrt(305)
        for a, b in ((first, second), (second, first)):
            for tolerance in (0, 0.9 * H):
                r = intersections(a, b, tolerance=tolerance, max_depth=0)
                self.assertEqual(r.pairs_checked, 1)
                self.assertTrue(r.clear)
            r = intersections(a, b, tolerance=0.95 * H, max_depth=0)
            (hit,) = r.contacts
            self.assertFalse(r.unresolved)
            self.check_sites(hit, a, b)
            self.assertEqual(hit.first.point, hit.second.point)
            assert_allclose(hit.distance, exact, rtol=2e-15)
            self.assertFalse(singular_intersections(a, b, tolerance=H).regions)

    def test_world_boxes_survive_incomplete_search(self):
        a, b = bowl(1), flat()
        before = spatial_bounds(a)
        u, v = np.mgrid[0:1:7j, 0:1:7j]
        for search in (intersections, singular_intersections):
            r = search(a, b, max_depth=0, tolerance=1e-12)
            (pair,) = r.unresolved
            for s, box in zip((a, b), pair, strict=True):
                points = s.point(u, v)
                self.assertTrue((points >= box.lower).all() and (points <= box.upper).all())
                self.assertTrue((np.abs(np.array(box.lower) - FAR) < 1).all())
            self.assertTrue(search(a, b, max_pairs=0).truncated)
        self.assertTrue(intersections(a, b, tolerance=1e-12, max_pairs=64).clear)
        self.assertEqual(before, spatial_bounds(a))

    def test_grazing_and_near_miss_in_both_orders(self):
        # z/H = 4*((3u-1)^2 + (3v-2)^2), translated by a whole spacing for the miss.
        a, b = bowl(0), flat()
        for first, second in ((a, b), (b, a)):
            (point,) = singular_intersections(first, second, tolerance=1e-12).points
            self.assertEqual(point.kind, "isolated")
            self.check_sites(point.contact, first, second)
            assert_allclose(point.contact.first.uv, [1 / 3, 2 / 3], atol=1e-13, rtol=0)
            (hit,) = intersections(first, second, tolerance=1e-12).contacts
            self.check_sites(hit, first, second)
            u, v = (hit.first if first is a else hit.second).uv
            self.assertLessEqual(4 * H * ((3 * u - 1) ** 2 + (3 * v - 2) ** 2), 1e-12)
        r = singular_intersections(bowl(1), b, tolerance=H * 2)
        self.assertFalse(r.points or r.regions)

    def test_subdivided_self_crossing_preserves_distinct_sites(self):
        curve = list(zip((9, -3, -3, 9), (-9, 13, -13, 9)))
        s = panel([[[x, y, z] for y in (0, 16)] for x, z in curve])
        r = intersections(s, max_depth=3, tolerance=1e-12)
        self.assertTrue(r.contacts)
        self.assertFalse(r.unresolved or r.truncated)
        for hit in r.contacts:
            self.check_sites(hit, s, s)
            assert_allclose(
                sorted([hit.first.uv[0], hit.second.uv[0]]), [0.25, 0.75], atol=2e-9, rtol=0
            )

    def test_planar_overlap_retains_world_boundary(self):
        a = plane(FAR)
        b = plane(FAR + [0.5, -0.25, 0], (0.75, 0.75, 0), (-0.75, 0.75, 0))
        (region,) = singular_intersections(a, b).regions
        self.assertEqual(len(region.boundary), 8)
        self.assertLess(region.deviation_bound, 1e-12)
        for hit in region.boundary:
            self.check_sites(hit, a, b)

    def test_closed_loop_checks_sag_before_rounding(self):
        origin = FAR * [1, -1, 1]
        a, b = circle(origin), flat(origin)
        for first, second in ((a, b), (b, a)):
            r = trace_intersections(
                first, second, chord_tolerance=0.04 * H, tolerance=1e-12, max_steps=100
            )
            self.assertFalse(r.issues)
            (curve,) = r.curves
            self.assertTrue(curve.closed)
            (span,) = curve.spans
            for hit in span:
                self.check_sites(hit, first, second)
            xy = np.array([q.first.uv for q in span]) - 0.5
            assert_allclose(np.linalg.norm(xy, axis=1), 0.25, atol=1e-10, rtol=0)
            sag = 0.25 - np.linalg.norm((xy[:-1] + xy[1:]) / 2, axis=1)
            self.assertLessEqual(sag.max() * 64, 0.04)

    def test_saddle_paths_and_world_node(self):
        a = panel([[[64 * i, 64 * j, (3 * i - 1) * (3 * j - 2)] for j in (0, 1)] for i in (0, 1)])
        b = flat()
        g = intersection_graph(a, b, tolerance=1e-12, chord_tolerance=0.05 * H, max_depth=0)
        self.assertFalse(g.issues)
        self.assertEqual(sorted(map(len, g.paths())), [2, 2])
        (node,) = [n for n in g.nodes if n.kind == "branch"]
        self.check_sites(node.contact, a, b)
        assert_allclose(node.contact.first.uv, [1 / 3, 2 / 3], atol=1e-13, rtol=0)

    def test_edited_mixed_cage_tracks_crease_and_smooth_seams(self):
        net = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0.5)])
        s = SplineMesh(FAR + net, [(0, 1, 2, 3), (1, 4, 2)], corner_rule="g2")
        handle = s.set_crease(1, 2)
        s.set_control_point(handle, FAR + [1, 0.5, 0.125])
        s.set_weight(handle, 1.25)
        cutter = plane(FAR + [0, 0.375, -1], (2, 0, 0), (0, 0, 2))
        self.assertTrue(intersections(s).clear)
        r = trace_intersections(s, cutter, tolerance=1e-11, chord_tolerance=5e-5)
        self.assertFalse(r.issues or r.search.unresolved)
        self.assertEqual(len(r.curves), 2)
        for curve in r.curves:
            self.assertEqual({curve.start_reason, curve.end_reason}, {"boundary", "crease"})
            self.assertGreater(len(curve.spans), 1)
            for span in curve.spans:
                for hit in span:
                    self.check_sites(hit, s, cutter)
                    self.assertLessEqual(hit.distance, 1e-11)

    def test_trim_midpoint_corrector_uses_trace_coordinates(self):
        origin = 2.0**30
        a, b = circle(origin), flat(origin)
        g = intersection_graph(a, b, tolerance=1e-12, chord_tolerance=0.5 * H)
        pair = views(a, b, g, (0.5, 0.5), (0.5, 0.5))
        r = synchronize_trims(*pair, gap_tolerance=0.002 * H, chord_tolerance=0.5 * H, max_depth=4)
        self.assertFalse(r.issues)
        self.assertGreater(len(r.seams[0].vertices), len(g.edges[0].spans[0]))
        self.assertTrue((np.abs(r.first.vertices - origin) < 1).all())
        (span,) = r.seams[0].spans
        xy = np.array([p.first.uv for p in span])
        mid = (xy[:-1] + xy[1:]) / 2
        exact = abs(np.sum((4 * mid - 2) ** 2, axis=1) - 1) * H
        assert_allclose(r.max_gap, exact.max(), atol=1e-16, rtol=0)

    def test_unrepresentable_shared_vertices_withhold_both_meshes(self):
        a, b = circle(FAR), flat()
        g = intersection_graph(a, b, tolerance=1e-12, chord_tolerance=0.5 * H)
        pair = views(a, b, g, (0.5, 0.5), (0.5, 0.5))
        r = synchronize_trims(*pair, gap_tolerance=0.002 * H, chord_tolerance=0.5 * H, max_depth=4)
        self.assertIsNone(r.first)
        self.assertIsNone(r.second)
        (issue,) = r.issues
        self.assertEqual(issue.reason, "position_precision")
        self.assertLessEqual(issue.gap, 0.002 * H)
        self.assertGreater(issue.error, 0.002 * H)
