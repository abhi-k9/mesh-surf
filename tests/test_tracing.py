"""Geometric tests of traced arcs, branch stops and UV handoffs."""

import unittest
from itertools import pairwise

import numpy as np
from numpy.testing import assert_allclose

from mesh_surf import (
    Contact,
    SplineMesh,
    SplinePanel,
    SurfaceSite,
    intersections,
    trace_intersections,
)

if __package__:
    from .test_g2 import cube
    from .test_spatial import bowl, mixed, plane, sheet
else:
    from test_g2 import cube
    from test_spatial import bowl, mixed, plane, sheet


def cut(y):
    return plane((0, y, -1), (2, 0, 0), (0, 0, 2))


def strip():
    return SplineMesh([(i, j, 0) for i in range(3) for j in range(2)], [(0, 2, 3, 1), (2, 4, 5, 3)])


def xyz(span):
    return np.array([s.first.point for s in span])


class TracingTests(unittest.TestCase):
    def one_curve(self, a, b=None, **kwargs):
        report = trace_intersections(a, b, **kwargs)
        self.assertFalse(report.issues)
        self.assertEqual(len(report.curves), 1)
        curve = report.curves[0]
        for span in curve.spans:
            self.assertGreaterEqual(len(span), 2)
            self.assertLessEqual(max(p.distance for p in span), kwargs.get("tolerance", 1e-8))
            for side, surf in (("first", a), ("second", a if b is None else b)):
                sites = [getattr(hit, side) for hit in span]
                self.assertEqual(len({site.chart for site in sites}), 1)
                chart = sites[0].chart
                args = () if chart is None else (chart,)
                points = surf.point(*args, *np.array([p.uv for p in sites]).T)
                assert_allclose(points, [site.point for site in sites], atol=1e-13, rtol=0)
            lengths = np.linalg.norm(np.diff(xyz(span), axis=0), axis=1)
            self.assertTrue(np.all(lengths > 0))
            if "max_step" in kwargs:
                self.assertLessEqual(max(lengths), kwargs["max_step"] + 1e-12)
        for left, right in pairwise(curve.spans):
            assert_allclose(left[-1].first.point, right[0].first.point, atol=1e-11, rtol=0)
            assert_allclose(left[-1].second.point, right[0].second.point, atol=1e-11, rtol=0)
        return curve

    def test_nonunit_knots_and_shorter_second_domain(self):
        sheet = SplinePanel(
            [[[i, j, 0] for j in (0, 1)] for i in (0, 1)],
            degree=1,
            knots=([-5, -5, 3, 3], [4, 4, 4.001, 4.001]),
        )
        cutter = plane((0.2, 0.3, -1), (0.7, 0, 0), (0, 0, 2))
        curve = self.one_curve(sheet, cutter, tolerance=1e-9, max_step=0.043)
        self.assertEqual((curve.start_reason, curve.end_reason), ("boundary", "boundary"))
        (span,) = curve.spans
        assert_allclose(sorted((span[0].first.uv[0], span[-1].first.uv[0])), [-3.4, 2.2])
        self.assertEqual({span[0].second.uv[0], span[-1].second.uv[0]}, {0, 1})
        assert_allclose(xyz(span)[:, 1], 0.3, atol=1e-11)

    def test_rounded_endpoints_of_oblique_sections(self):
        rng = np.random.default_rng(1)
        for basis in rng.normal(size=(10, 4, 3)):
            a, b = [plane(-0.5 * (p + q), p, q) for p, q in (basis[:2], basis[2:])]
            c = self.one_curve(a, b)
            self.assertEqual((c.start_reason, c.end_reason), ("boundary", "boundary"))

    def test_adaptive_circle_sag_and_single_lap(self):
        previous = 0
        for radius, tol in ((0.2, 0.002), (0.2, 0.0002), (0.01, 0.0005), (1e-5, 2e-8)):
            c = self.one_curve(bowl(-(radius**2)), plane(), chord_tolerance=tol, max_steps=160)
            self.assertTrue(c.closed)
            (span,) = c.spans
            self.assertEqual(span[0], span[-1])
            p = xyz(span)[:, :2] - [0.33, 0.67]
            angle = np.unwrap(np.arctan2(p[:, 1], p[:, 0]))
            self.assertAlmostEqual(abs(angle[-1] - angle[0]), 2 * np.pi)
            mids = 0.5 * (p[:-1] + p[1:])
            self.assertLessEqual(max(abs(np.linalg.norm(mids, axis=1) - radius)), tol)
            if radius == 0.2:
                self.assertGreater(len(span), 2 * previous)
                previous = len(span)

    def test_weighted_cage_rotated_seams_and_reversed_query(self):
        mesh, cutter = cube(), plane((0, 0, 0.5))
        for a, b, side in ((mesh, cutter, "first"), (cutter, mesh, "second")):
            c = self.one_curve(a, b, chord_tolerance=0.001)
            self.assertTrue(c.closed)
            self.assertEqual({getattr(s[0], side).chart for s in c.spans}, {2, 3, 4, 5})
            self.assertEqual(c.spans[0][0], c.spans[-1][-1])
            for left, right in pairwise(c.spans):
                for endpoint in (left[-1], right[0]):
                    self.assertTrue({0, 1}.intersection(getattr(endpoint, side).uv))

    def test_mixed_triangle_quad_and_moved_crease(self):
        mesh, cutter = mixed(), cut(0.35)
        arc = self.one_curve(mesh, cutter, chord_tolerance=0.0005)
        self.assertEqual((arc.start_reason, arc.end_reason), ("boundary", "boundary"))
        charts = {s[0].first.chart for s in arc.spans}
        self.assertTrue(all(charts.intersection(mesh.charts(face)) for face in (0, 1)))
        handle = mesh.set_crease(1, 2)
        mesh.set_control_point(handle, mesh.control_points[handle] + [0, 0, 0.08])
        report = trace_intersections(mesh, cutter, chord_tolerance=0.0005)
        self.assertEqual(len(report.curves), 2)
        for c in report.curves:
            self.assertEqual({c.start_reason, c.end_reason}, {"boundary", "crease"})

    def test_simultaneous_mesh_transitions_and_section_on_a_seam(self):
        a = strip()
        b = SplineMesh(
            [(i, 0.5, 2 * j - 1) for i in range(3) for j in range(2)], [(2, 3, 1, 0), (5, 3, 2, 4)]
        )
        arc = self.one_curve(a, b)
        self.assertEqual(
            [(s[0].first.chart, s[0].second.chart) for s in arc.spans], [(0, 0), (1, 1)]
        )
        along = self.one_curve(a, plane((1, 0, -0.5), (0, 1, 0), (0, 0, 1)))
        self.assertEqual(len(along.spans), 1)
        assert_allclose(xyz(along.spans[0])[:, 0], 1.0)

    def test_narrow_nested_detail_between_flat_samples(self):
        mesh, cutter = sheet(), cut(0.5)
        for _ in range(6):
            handle = mesh.insert_face_point(0)
        mesh.set_control_point(handle, mesh.control_points[handle] + [0, 0, 0.003])
        hit = intersections(mesh, cutter).contacts[0]
        self.assertLess(hit.first.uv[0], 0.25)
        c = self.one_curve(mesh, cutter, seeds=[hit], chord_tolerance=1e-5)
        self.assertEqual((c.start_reason, c.end_reason), ("boundary", "boundary"))
        self.assertAlmostEqual(xyz(c.spans[0])[:, 2].max(), mesh.point(0, 0.5, 0.5)[2])

    def test_sharp_panel_and_chart_knots(self):
        panel = SplinePanel(
            [[[x, y, z] for y in (0, 1)] for x, z in [(0, 0), (0.5, 0.2), (1, 0)]], degree=1
        )
        mesh = mixed()
        mesh.insert_segment(0, "u", 0.42, continuity=0)
        for surface, value in ((panel, 0.5), (mesh, 0.42)):
            r = trace_intersections(surface, cut(0.35), chord_tolerance=0.001)
            self.assertEqual(len(r.curves), 2)
            for c in r.curves:
                self.assertEqual({c.start_reason, c.end_reason}, {"boundary", "crease"})
                hit = c.spans[0][0] if c.start_reason == "crease" else c.spans[-1][-1]
                self.assertEqual(hit.first.uv[0], value)

    def test_tangency_classification_and_offset_gap(self):
        saddle = SplinePanel(
            [[[i, j, (i - 0.5) * (j - 0.5)] for j in (0, 1)] for i in (0, 1)], degree=1
        )
        line = plane(b=(0, 0, 0))
        for surface, expected in (
            (bowl(0), "isolated"),
            (saddle, "branch"),
            (plane(), "tangent"),
            (line, "singular"),
            (bowl(1e-9), "unresolved"),
        ):
            r = trace_intersections(plane(), surface)
            self.assertFalse(r.curves)
            self.assertEqual([q.reason for q in r.issues], [expected])
        # Reversing a normal must leave the contact type unchanged.
        flipped = plane((1, 0, 0), (-1, 0, 0))
        self.assertEqual(trace_intersections(bowl(0), flipped).issues[0].reason, "isolated")

    def test_trace_stops_before_switching_branches(self):
        saddle = SplinePanel(
            [[[i, j, (i - 0.5) * (j - 0.5)] for j in (0, 1)] for i in (0, 1)], degree=1
        )
        site = SurfaceSite(None, (0.5, 0.3), (0.5, 0.3, 0.0))
        c = self.one_curve(saddle, plane(), seeds=[Contact(site, site, 0)])
        self.assertEqual({c.start_reason, c.end_reason}, {"boundary", "branch"})
        xy = xyz(c.spans[0])
        assert_allclose(xy[:, 0], 0.5)
        self.assertAlmostEqual(xy[:, 1].max(), 0.5, delta=2e-7)

    def test_close_parallel_branches_are_distinct(self):
        # The two roots are closer than the requested chord error.
        z = np.array([0.25, -0.25, 0.25]) - 1e-10
        s = SplinePanel([[[i / 2, j, v] for j in (0, 1)] for i, v in enumerate(z)], degree=(2, 1))
        sites = [SurfaceSite(None, (x, 0.5), (x, 0.5, 0.0)) for x in (0.49999, 0.50001)]
        r = trace_intersections(s, plane(), seeds=[Contact(p, p, 0) for p in sites])
        self.assertEqual(len(r.curves), 2)
        for c, site in zip(r.curves, sites):
            assert_allclose(xyz(c.spans[0])[:, 0], site.uv[0], atol=1e-10, rtol=0)

    def test_one_cell_self_crossing_and_swapped_seed(self):
        curve = zip((0.25, -1 / 12, -1 / 12, 0.25), (-3 / 32, 13 / 96, -13 / 96, 3 / 32))
        s = SplinePanel([[[x, y, z] for y in (0, 0.25)] for x, z in curve], degree=(3, 1))
        hit = intersections(s).contacts[0]
        duplicate = Contact(hit.second, hit.first, hit.distance)
        for kwargs in ({}, {"seeds": [hit, duplicate]}):
            arc = self.one_curve(s, **kwargs)
            (span,) = arc.spans
            self.assertEqual({span[0].first.uv[1], span[-1].first.uv[1]}, {0, 1})
            for p in span:
                assert_allclose(sorted((p.first.uv[0], p.second.uv[0])), [0.25, 0.75])
        with self.assertRaises(ValueError):
            trace_intersections(s, seeds=[Contact(hit.first, hit.first, 0)])

    def test_self_seed_on_an_ordinary_seam(self):
        site = SurfaceSite(0, (1, 0.25), (1, 0.25, 0))
        other = SurfaceSite(1, (0, 0.25), (1, 0.25, 0))
        with self.assertRaises(ValueError):
            trace_intersections(strip(), seeds=[Contact(site, other, 0)])

    def test_budget_stops_and_live_seeds(self):
        a, b = plane(), cut(0.3)
        r = trace_intersections(a, b, max_pairs=0)
        self.assertTrue(r.search.truncated)
        self.assertFalse(r.curves)
        r = trace_intersections(a, bowl(0.01), max_depth=0)
        self.assertTrue(r.search.unresolved)
        hit = intersections(a, b).contacts[0]
        r = trace_intersections(a, b, seeds=[hit], max_steps=1)
        self.assertIsNone(r.search)
        (c,) = r.curves
        self.assertEqual((c.start_reason, c.end_reason), ("step_limit", "step_limit"))
        self.assertEqual(len(c.spans[0]), 3)
        a.set_control_point(0, (0, 0, 1))
        self.assertEqual(c.spans[0][1].first.point[2], 0)
        with self.assertRaisesRegex(ValueError, "no longer agree"):
            trace_intersections(a, b, seeds=[hit])

    def test_arguments(self):
        for name, value in (
            ("max_steps", -1),
            ("max_step", 0),
            ("tolerance", np.inf),
            ("chord_tolerance", np.nan),
        ):
            with self.assertRaises(ValueError):
                trace_intersections(plane(), plane(), **{name: value})
        with self.assertRaises(TypeError):
            trace_intersections(plane(), plane(), seeds=[None])
        with self.assertRaises(TypeError):
            trace_intersections(object(), seeds=[])
