"""Component discovery in a single product of two spline cells."""

import unittest
from math import comb

import numpy as np
from numpy.testing import assert_allclose

from mesh_surf import SplinePanel, intersections, trace_intersections

if __package__:
    from .test_spatial import mixed, plane, sheet
    from .test_tracing import cut, strip
else:
    from test_spatial import mixed, plane, sheet
    from test_tracing import cut, strip


def graph(f, n):
    """Represent a polynomial of bidegree at most (n,n) by collocation."""
    x = np.linspace(0, 1, n + 1)
    b = np.column_stack([comb(n, i) * x**i * (1 - x) ** (n - i) for i in range(n + 1)])
    u, v = np.meshgrid(x, x, indexing="ij")
    z = np.linalg.solve(b, np.linalg.solve(b, f(u, v)).T).T
    return SplinePanel(np.stack((u, v, z), axis=2), degree=n)


def rings(first, second):
    def f(x, y):
        return np.prod([(x - a) ** 2 + (y - b) ** 2 - r**2 for a, b, r in (first, second)], axis=0)

    return graph(f, 4)


def points(curve):
    return np.array([p.first.point for span in curve.spans for p in span])


class ComponentTests(unittest.TestCase):
    def isolated(self, a, b, count, **kwargs):
        r = trace_intersections(a, b, isolate=True, chord_tolerance=0.001, **kwargs)
        self.assertFalse(r.issues)
        self.assertFalse(r.search.unresolved)
        self.assertFalse(r.search.truncated)
        self.assertEqual(len(r.curves), count)
        return r.curves

    def test_concentric_loops_in_one_cell(self):
        radii = (0.09, 0.32)
        g = rings(*[(0.44, 0.52, r) for r in radii])
        p = plane()
        self.assertEqual(len(g.cells), 1)
        self.assertEqual(len(intersections(g, p).contacts), 1)
        curves = self.isolated(g, p, 2)
        found = []
        for c in curves:
            self.assertTrue(c.closed)
            d = np.linalg.norm(points(c)[:, :2] - [0.44, 0.52], axis=1)
            assert_allclose(d, d[0], atol=1e-9, rtol=0)
            found.append(d[0])
        assert_allclose(sorted(found), radii, atol=1e-9, rtol=0)

    def test_small_loop_separate_from_large_loop_and_reverse(self):
        circles = ((0.25, 0.41, 0.15), (0.805, 0.657, 0.011))
        g = rings(*circles)
        p = plane()
        for a, b in ((g, p), (p, g)):
            arcs = self.isolated(a, b, 2, max_depth=8)
            for arc, (x, y, r) in zip(sorted(arcs, key=lambda c: points(c)[:, 0].mean()), circles):
                self.assertTrue(arc.closed)
                d = np.linalg.norm(points(arc)[:, :2] - [x, y], axis=1)
                assert_allclose(d, r, atol=1e-9, rtol=0)

    def test_open_section_with_hidden_loop(self):
        g = graph(lambda u, v: (u - 0.5) * ((u - 0.81) ** 2 + (v - 0.25) ** 2 - 0.06**2), 3)
        p = plane()
        self.assertEqual(len(trace_intersections(g, p).curves), 1)
        line, circle = sorted(self.isolated(g, p, 2), key=lambda c: c.closed)
        self.assertEqual((line.start_reason, line.end_reason), ("boundary", "boundary"))
        self.assertTrue(circle.closed)
        assert_allclose(points(line)[:, 0], 0.5)
        assert_allclose(np.linalg.norm(points(circle)[:, :2] - [0.81, 0.25], axis=1), 0.06)

    def test_monotone_u_does_not_exclude_reentry_through_v(self):
        # The intersection satisfies v=(u-0.41)^2-0.02 and leaves v>=0.
        g = graph(lambda u, v: v - (u - 0.41) ** 2 + 0.02, 2)
        p = plane()
        self.assertEqual(len(intersections(g, p).contacts), 1)
        r = trace_intersections(g, p, isolate=True, max_depth=0, chord_tolerance=0.001)
        self.assertEqual(r.search.pairs_checked, 1)
        self.assertEqual(len(r.search.unresolved), 1)
        self.assertEqual(len(r.curves), 2)
        for arcs in (r.curves, self.isolated(g, p, 2)):
            ranges = sorted((points(c)[:, 0].min(), points(c)[:, 0].max()) for c in arcs)
            assert_allclose(
                ranges, [[0, 0.41 - np.sqrt(0.02)], [0.41 + np.sqrt(0.02), 1]], atol=1e-10
            )

    def test_very_close_parallel_components(self):
        g = graph(lambda u, v: (u - 0.49999) * (u - 0.50001), 2)
        p = plane()
        low = intersections(g, p, isolate=True, tolerance=1e-12, max_depth=5)
        self.assertTrue(low.unresolved)
        self.assertFalse(low.clear)
        curves = self.isolated(g, p, 2, tolerance=1e-12, max_depth=20, max_pairs=50)
        assert_allclose(
            sorted(points(c)[0, 0] for c in curves), [0.49999, 0.50001], rtol=0, atol=1e-10
        )

    def test_extruded_cubic_and_pair_budget(self):
        g = graph(lambda u, v: (u - 0.19) * (u - 0.5) * (u - 0.81), 3)
        p = plane()
        r = intersections(g, p, isolate=True, max_pairs=1)
        self.assertTrue(r.truncated)
        self.assertEqual(r.pairs_checked, 1)
        self.assertTrue(r.contacts)
        self.assertFalse(r.clear)
        r = intersections(g, p, isolate=True, max_depth=0)
        self.assertTrue(r.contacts and r.unresolved)
        self.assertFalse(r.truncated)
        arcs = self.isolated(g, p, 3, max_pairs=12)
        assert_allclose(sorted(points(c)[0, 0] for c in arcs), [0.19, 0.5, 0.81])

    def test_self_intersection_and_adjacent_chart_selection(self):
        curve = zip((0.25, -1 / 12, -1 / 12, 0.25), (-3 / 32, 13 / 96, -13 / 96, 3 / 32))
        s = SplinePanel([[[x, y, z] for y in (0, 0.25)] for x, z in curve], degree=(3, 1))
        (c,) = self.isolated(s, None, 1)
        for hit in c.spans[0]:
            assert_allclose(sorted((hit.first.uv[0], hit.second.uv[0])), [0.25, 0.75])
        m = strip()
        self.assertTrue(intersections(m, isolate=True).clear)
        for i in (4, 5):
            m.set_control_point(i, [0.2, i - 4, 0])
        r = intersections(m, isolate=True, first_charts=[1], second_charts=[0], max_depth=1)
        self.assertTrue(r.contacts)
        self.assertTrue(r.unresolved)
        for hit in r.contacts:
            self.assertEqual((hit.first.chart, hit.second.chart), (1, 0))
            self.assertTrue(hit.first.uv[0] > 0 or hit.second.uv[0] < 1)

    def test_edited_mixed_mesh_and_local_knot(self):
        m = mixed()
        cutter = cut(0.35)
        (arc,) = self.isolated(m, cutter, 1)
        self.assertGreater(len(arc.spans), 2)
        h = m.set_crease(1, 2)
        m.set_control_point(h, m.control_points[h] + [0, 0, 0.03])
        for c in self.isolated(m, cutter, 2):
            self.assertIn("crease", (c.start_reason, c.end_reason))
        s = sheet()
        edit = s.insert_segment(0, "u", 0.53125, 0.375, 0.625, continuity=0)
        weights = s.basis(0, 0.53125, 0.5)
        handle = max(edit.created, key=lambda i: weights.get(i, 0))
        self.assertTrue(intersections(s, plane((0, 0, 0.02)), isolate=True).clear)
        s.set_control_point(handle, s.control_points[handle] + [0, 0, 0.5])
        s.set_weight(handle, 1.02)
        for c in self.isolated(s, plane((0, 0, 0.02)), 2):
            self.assertEqual((c.start_reason, c.end_reason), ("crease", "crease"))

    def test_nontransverse_and_empty_reports(self):
        p = plane()
        for other in (plane(), graph(lambda u, v: (u - 0.33) ** 2 + (v - 0.67) ** 2, 2)):
            r = intersections(p, other, isolate=True, max_depth=3)
            self.assertTrue(r.contacts and r.unresolved)
            self.assertFalse(r.clear)
        self.assertTrue(intersections(p, plane((0, 0, 1)), isolate=True).clear)
        self.assertTrue(intersections(p, isolate=True).clear)
        with self.assertRaises(TypeError):
            intersections(p, isolate="no")
        with self.assertRaises(ValueError):
            trace_intersections(p, seeds=[], isolate=True)
