"""Common samples, trim ownership, sewing gaps and mesh connectivity."""

import unittest
from collections import Counter
from dataclasses import replace
from itertools import pairwise

import numpy as np
from numpy.testing import assert_allclose

from mesh_surf import (
    SplineMesh,
    SplinePanel,
    TrimmedSurface,
    intersection_graph,
    surface_regions,
    synchronize_trims,
)

if __package__:
    from .test_isolation import graph
    from .test_singular import saddle
    from .test_spatial import bowl, plane
    from .test_tracing import strip
else:
    from test_isolation import graph
    from test_singular import saddle
    from test_spatial import bowl, plane
    from test_tracing import strip


def wall(weight=1):
    return SplinePanel(
        [[[u, 0.4, v - 0.5] for v in (0, 1)] for u in (0, 1)],
        degree=1,
        weights=[[1, 1], [weight, weight]],
    )


def views(a, b, g, x, y):
    result = []
    for s, side, address in zip((a, b), ("first", "second"), (x, y), strict=True):
        r = surface_regions(s, g, side=side)
        if r.issues:
            raise AssertionError(r.issues)
        ids = r.locate(*address[-2:], chart=address[0] if len(address) == 3 else None)
        result.append(TrimmedSurface(s, r, keep=ids))
    return tuple(result)


def directed(triangles):
    return Counter((int(a), int(b)) for tri in triangles for a, b in zip(tri, tri[[1, 2, 0]]))


def undirected(edges):
    return {tuple(sorted(e)) for e in edges}


class SyncTests(unittest.TestCase):
    def checked(self, pair, **options):
        report = synchronize_trims(*pair, **options)
        self.assertFalse(report.issues)
        self.assertEqual(report.max_gap, max(s.max_gap for s in report.seams))
        m, n = report.first, report.second
        self.assertIs(m.vertices, n.vertices)
        self.assertFalse(m.vertices.flags.writeable)
        tol = options.get("chord_tolerance", 0.001)
        gap = options.get("gap_tolerance", 0.0001)
        common = set()
        ids = set()
        for seam in report.seams:
            self.assertLessEqual(seam.max_gap, gap)
            self.assertLessEqual(seam.vertex_gap, seam.max_gap)
            self.assertEqual(len(seam.vertices), 1 + sum(len(s) - 1 for s in seam.spans))
            chords = list(pairwise(seam.vertices))
            self.assertEqual(len(chords), len(undirected(chords)))
            common.update(undirected(chords))
            ids.update(seam.vertices)
            for mesh, forward in ((m, seam.first_forward), (n, seam.second_forward)):
                boundary = set(map(tuple, mesh.boundary_edges))
                self.assertTrue(all((e if forward else e[::-1]) in boundary for e in chords))
            offset = 0
            for span in seam.spans:
                values = []
                for view, side in zip(report.views, ("first", "second"), strict=True):
                    sites = [getattr(p, side) for p in span]
                    args = () if sites[0].chart is None else (sites[0].chart,)
                    uv = np.array([p.uv for p in sites])
                    self.assertTrue(view.on_boundary(*args, *uv.T).all())
                    assert_allclose(
                        view.point(*args, *uv.T), [p.point for p in sites], atol=2e-12, rtol=0
                    )
                    t = np.arange(5)[None, :, None] / 4
                    points = uv[:-1, None] * (1 - t) + uv[1:, None] * t
                    values.append(view.surface.point(*args, *points.transpose(2, 0, 1)))
                measured = np.linalg.norm(values[0] - values[1], axis=2)
                self.assertLessEqual(measured.max(), seam.max_gap + 2e-12)
                xyz = m.vertices[list(seam.vertices[offset : offset + len(span)])]
                line = xyz[:-1, None] * (1 - t) + xyz[1:, None] * t
                for value in values:
                    self.assertLessEqual(np.linalg.norm(line - value, axis=2).max(), tol + 2e-12)
                offset += len(span) - 1
        # No extra shared diagonal, no hanging seam vertex and no UV loss.
        self.assertEqual(set(m.triangles.flat) & set(n.triangles.flat), ids)
        self.assertEqual(
            undirected(directed(m.triangles)) & undirected(directed(n.triangles)), common
        )
        self.assertEqual(set(m.triangles.flat) | set(n.triangles.flat), set(range(len(m.vertices))))
        for view, mesh in zip(report.views, (m, n), strict=True):
            self.assertLessEqual(mesh.max_error, tol)
            self.assertFalse(mesh.truncated)
            self.assertFalse(mesh.triangles.flags.writeable)
            self.assertFalse(mesh.boundary_edges.flags.writeable)
            self.assertEqual(max(directed(mesh.triangles).values()), 1)
            a, b, c = mesh.uv.transpose(1, 2, 0)
            area = ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2
            self.assertTrue((area > 0).all())
            self.assertAlmostEqual(area.sum(), sum(r.uv_area for r in view.regions), places=11)
            for chart in np.unique(mesh.charts):
                rows = mesh.charts == chart
                args = () if chart == -1 else (chart,)
                uv = mesh.uv[rows]
                self.assertTrue(view.contains(*args, *uv.mean(axis=1).T).all())
                exact = view.surface.point(*args, *uv.transpose(2, 0, 1))
                error = np.linalg.norm(exact - mesh.vertices[mesh.triangles[rows]], axis=2)
                self.assertLessEqual(error.max(), min(tol, gap) + 2e-12)
        return report

    def test_rational_speed_mismatch_native_knots_and_reverse(self):
        s = SplinePanel(
            [[[u, v, 0] for v in (0, 1)] for u in (0, 1)],
            degree=1,
            knots=([-3, -3, 5, 5], [3, 3, 3.001, 3.001]),
        )
        p = wall(3)
        g = intersection_graph(s, p, chord_tolerance=0.005)
        pair = views(s, p, g, (-2, 3.0001), (0.2, 0.7))
        report = self.checked(pair, gap_tolerance=2e-4, chord_tolerance=0.005)
        (seam,) = report.seams
        self.assertNotEqual(seam.first_forward, seam.second_forward)
        self.assertGreater(len(seam.vertices), len(g.edges[0].spans[0]))
        self.assertLess(seam.vertex_gap, 1e-8)
        self.assertGreater(seam.max_gap, 100 * seam.vertex_gap)
        # Inverse of x=3s/(1+2s). The trace is straight in space.
        x = np.array([(c.first.uv[0] + 3) / 8 for c in seam.spans[0]])
        t = np.array([c.second.uv[0] for c in seam.spans[0]])
        assert_allclose(t, x / (3 - 2 * x), atol=1e-8, rtol=0)

    def test_closed_cap_no_duplicate_diagonals_or_input_changes(self):
        a, b = bowl(-0.04), plane()
        g = intersection_graph(a, b, chord_tolerance=0.005)
        center = 0.33, 0.67
        pair = views(a, b, g, center, center)
        initial = pair[0].regions[0].uv_area
        report = self.checked(pair, gap_tolerance=0.0002, chord_tolerance=0.004)
        (seam,) = report.seams
        self.assertEqual(seam.vertices[0], seam.vertices[-1])
        self.assertEqual(seam.first_forward, seam.second_forward)
        self.assertEqual(initial, pair[0].regions[0].uv_area)
        self.assertGreater(report.views[0].regions[0].uv_area, initial)
        self.assertEqual(len(report.first.boundary_edges), len(seam.vertices) - 1)
        # Reverse the cap for compatible orientation. Check a closed sphere topology.
        triangles = np.vstack((report.first.triangles, report.second.triangles[:, ::-1]))
        edges = directed(triangles)
        self.assertTrue(all(edges[b, a] == value == 1 for (a, b), value in edges.items()))
        self.assertEqual(len(report.first.vertices) - len(edges) // 2 + len(triangles), 2)
        again = self.checked(report.views, gap_tolerance=0.0002, chord_tolerance=0.004)
        self.assertEqual(again.seams, report.seams)

    def test_closed_hole_and_cross_chart_spans(self):
        s = strip()
        p = graph(lambda u, v: 4 * (u - 0.5) ** 2 + (v - 0.53) ** 2 - 0.3**2, 2)
        for i, x in p.control_points.items():
            p.set_control_point(i, x * [2, 1, 1])
        g = intersection_graph(s, p, chord_tolerance=0.005)
        result = self.checked(
            views(s, p, g, (0, 0, 0.2), (0.5, 0.53)), gap_tolerance=0.0005, chord_tolerance=0.005
        )
        (edge,) = result.seams
        self.assertGreater(len(edge.spans), 1)
        self.assertEqual({s[0].first.chart for s in edge.spans}, {0, 1})
        self.assertNotEqual(edge.first_forward, edge.second_forward)
        self.assertGreater(len(result.first.boundary_edges), len(result.second.boundary_edges))

    def test_crease_nodes_on_mixed_cage(self):
        s = SplineMesh(
            [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0.5, 0)],
            [(0, 1, 2, 3), (1, 4, 2)],
            corner_rule="g2",
        )
        s.set_crease(1, 2)
        p = graph(lambda u, v: (1.6 * u - 0.89) ** 2 + (v - 0.57) ** 2 - 0.28**2, 2)
        for i, x in p.control_points.items():
            p.set_control_point(i, x * [1.6, 1, 1])
        g = intersection_graph(s, p, chord_tolerance=0.005)
        self.assertEqual([n.kind for n in g.nodes], ["crease", "crease"])
        result = self.checked(
            views(s, p, g, (0, 0.1, 0.1), (0.89 / 1.6, 0.57)),
            gap_tolerance=0.0005,
            chord_tolerance=0.003,
        )
        a, b = result.seams
        self.assertEqual(len(set(a.vertices) & set(b.vertices)), 2)
        self.assertEqual(set(result.first.charts), set(range(7)))

    def test_cut_on_existing_seam_uses_either_chart(self):
        a, b = strip(), plane((1, 0, -0.5), (0, 1, 0), (0, 0, 1))
        g = intersection_graph(a, b)
        for chart in (0, 1):
            result = self.checked(views(a, b, g, (chart, 0.5, 0.5), (0.2, 0.1)))
            self.assertEqual(set(result.first.charts), {chart})
            self.assertEqual(len(result.seams), 1)

    def test_branch_node_shared_by_two_edges(self):
        a, b = saddle(), plane()
        g = intersection_graph(a, b)
        r = self.checked(views(a, b, g, (0.1, 0.1), (0.1, 0.1)))
        x, y = r.seams
        self.assertEqual(len(set(x.vertices) & set(y.vertices)), 1)
        # Only the common edge of adjacent sectors is eligible.
        r = self.checked(views(a, b, g, (0.1, 0.1), (0.1, 0.8)))
        self.assertEqual(len(r.seams), 1)
        self.failed(views(a, b, g, (0.1, 0.1), (0.8, 0.8)), "no_shared_edge")

    def test_pinched_holes(self):
        s = graph(lambda u, v: (v - 0.5) ** 2 + (u - 0.5) ** 2 * ((u - 0.5) ** 2 - 0.36**2), 4)
        p = plane()
        result = self.checked(
            views(s, p, intersection_graph(s, p, chord_tolerance=0.005), (0.1, 0.1), (0.1, 0.1)),
            chord_tolerance=0.005,
        )
        x, y = result.seams
        self.assertEqual(len(set(x.vertices) & set(y.vertices)), 1)
        self.assertEqual(len(result.views[0].regions[0].holes), 2)

    def failed(self, pair, reason, **options):
        result = synchronize_trims(*pair, **options)
        self.assertIsNone(result.max_gap)
        self.assertIsNone(result.first)
        self.assertIsNone(result.second)
        self.assertFalse(result.seams or result.views)
        (issue,) = result.issues
        self.assertEqual(issue.reason, reason)
        return issue

    def test_limits_withhold_both_meshes(self):
        a, b = plane(), wall(3)
        g = intersection_graph(a, b)
        pair = views(a, b, g, (0.2, 0.1), (0.2, 0.6))
        issue = self.failed(pair, "depth_limit", max_depth=0)
        self.assertGreater(issue.gap, 0.0001)
        self.assertEqual(issue.edge, 0)
        self.failed(pair, "segment_limit", max_segments=0)
        self.failed(pair, "segment_limit", max_segments=len(g.edges[0].spans[0]) - 1)
        self.failed(pair, "mesh_limit", max_triangles=1, gap_tolerance=0.01, chord_tolerance=0.01)
        self.failed(pair, "mesh_limit", max_triangles=100)

    def test_displaced_graph_site_is_not_welded(self):
        a, b = plane(), wall()
        g = intersection_graph(a, b)
        (e,) = g.edges
        (span,) = e.spans
        c = span[1]
        x, y = c.second.uv
        uv = (x + 0.001, y)
        moved = replace(c.second, uv=uv, point=tuple(b.point(*uv)))
        # Both individual UV sites still evaluate correctly. Their stored
        # paired distance is stale and must never be trusted for sewing.
        bad = (span[0], replace(c, second=moved), *span[2:])
        g = replace(g, edges=(replace(e, spans=(bad,)),))
        issue = self.failed(views(a, b, g, (0.2, 0.1), (0.2, 0.7)), "vertex_gap")
        self.assertAlmostEqual(issue.gap, 0.001)

    def test_stale_and_incompatible_inputs(self):
        a, b = plane(), wall()
        g = intersection_graph(a, b)
        x, y = views(a, b, g, (0.1, 0.1), (0.2, 0.7))
        _, other = views(a, b, intersection_graph(a, b), (0.1, 0.1), (0.2, 0.7))
        for pair in ((y, x), (x, other), (x, x)):
            with self.assertRaises(ValueError):
                synchronize_trims(*pair)
        both = TrimmedSurface(a, surface_regions(a, g), keep=[0, 1])
        self.failed((both, y), "ambiguous_bank")
        for options in (
            {"gap_tolerance": 0},
            {"chord_tolerance": np.nan},
            {"max_depth": -1},
            {"max_segments": 0.5},
            {"max_triangles": -1},
        ):
            with self.assertRaises(ValueError):
                synchronize_trims(x, y, **options)
        report = self.checked((x, y))
        a.set_weight(0, 0.7)
        self.assertTrue(all(v.stale for v in report.views))
        with self.assertRaisesRegex(ValueError, "stale"):
            synchronize_trims(x, y)
        self.assertTrue(report.seams)


class PoleSyncTests(unittest.TestCase):
    def test_synchronized_limiting_normals(self):
        s = SplineMesh(
            [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0.5, 0)], [(0, 1, 2, 3), (1, 4, 2)]
        )
        p = plane((0.4, 0, -0.5), (0, 1, 0), (0, 0, 1))
        g = intersection_graph(s, p, chord_tolerance=0.01)
        pair = views(s, p, g, (4, 0.5, 0.5), (0.3, 0.25))
        r = synchronize_trims(
            *pair,
            normal_tolerance=1.0,
            bound_normals=True,
            allow_poles=True,
            chord_tolerance=0.05,
            gap_tolerance=0.01,
            max_depth=4,
        )
        self.assertFalse(r.issues)
        self.assertLess(r.normal_bound, 1.0e-4)
        self.assertIs(r.first.vertices, r.second.vertices)
        with self.assertRaises(ValueError):
            synchronize_trims(*pair, allow_poles=True)
