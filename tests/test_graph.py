"""Connectivity of paired-UV intersections, including non-simple graphs."""

import unittest
from collections import Counter
from itertools import pairwise

import numpy as np
from numpy.testing import assert_allclose

from mesh_surf import EdgeEnd, SplineMesh, SplinePanel, intersection_graph

if __package__:
    from .test_g2 import cube
    from .test_isolation import graph
    from .test_singular import saddle
    from .test_spatial import bowl, mixed, plane
    from .test_tracing import cut, strip
else:
    from test_g2 import cube
    from test_isolation import graph
    from test_singular import saddle
    from test_spatial import bowl, mixed, plane
    from test_tracing import cut, strip


def coordinates(path, result):
    for entry in path:
        edge = result.edges[entry.edge]
        points = [p.first.point for span in edge.spans for p in span]
        yield np.array(points if entry.at_start else points[::-1])


def double():
    return graph(lambda u, v: (u - 0.24) * (u - 0.63) * (v - 0.39), 2)


class GraphTests(unittest.TestCase):
    def checked(self, a, b=None, **kwargs):
        g = intersection_graph(a, b, **kwargs)
        self.assertFalse(g.issues)
        self.assertFalse(g.search.truncated or g.singular.truncated)
        seen = []
        for i, node in enumerate(g.nodes):
            for end in node.ends:
                e = g.edges[end.edge]
                self.assertEqual(e.start if end.at_start else e.end, i)
                hit = e.spans[0][0] if end.at_start else e.spans[-1][-1]
                assert_allclose(node.contact.first.point, hit.first.point, atol=1e-11, rtol=0)
                seen.append(end)
            paired = [end for pair in node.continuations for end in pair]
            self.assertEqual(len(paired), len(set(paired)))
            self.assertTrue(set(paired).issubset(node.ends))
        self.assertCountEqual(
            seen, [EdgeEnd(i, side) for i in range(len(g.edges)) for side in (False, True)]
        )
        for e in g.edges:
            for span in e.spans:
                self.assertGreaterEqual(len(span), 2)
                self.assertLessEqual(max(q.distance for q in span), kwargs.get("tolerance", 1e-8))
                for attr, surface in (("first", a), ("second", a if b is None else b)):
                    sites = [getattr(q, attr) for q in span]
                    (chart,) = {s.chart for s in sites}
                    args = () if chart is None else (chart,)
                    uv = np.array([s.uv for s in sites])
                    xyz = surface.point(*args, *uv.T)
                    assert_allclose(xyz, [s.point for s in sites], atol=2e-13, rtol=0)
                    chords = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
                    self.assertGreater(chords.min(), 0)
                    self.assertLessEqual(chords.max(), kwargs.get("max_step", np.inf) + 1e-10)
            for left, right in pairwise(e.spans):
                assert_allclose(left[-1].first.point, right[0].first.point, atol=1e-11, rtol=0)
                assert_allclose(left[-1].second.point, right[0].second.point, atol=1e-11, rtol=0)
        self.assertCountEqual([end.edge for path in g.paths() for end in path], range(len(g.edges)))
        for path in g.paths():
            spans = list(g.path_spans(path))
            self.assertEqual(len(spans), sum(len(g.edges[p.edge].spans) for p in path))
            expected = np.vstack(list(coordinates(path, g)))
            assert_allclose([p.first.point for s in spans for p in s], expected, atol=0, rtol=0)
            for x, y in pairwise(coordinates(path, g)):
                assert_allclose(x[-1], y[0], atol=1e-11, rtol=0)
                # Each continuation follows the same tangent through the node.
                d, f = x[-1] - x[-2], y[1] - y[0]
                self.assertGreater(d @ f, 0.85 * np.linalg.norm(d) * np.linalg.norm(f))
        return g

    def test_four_rays_two_paths_and_snapshot(self):
        a = saddle()
        for b in (plane(), plane((1, 0, 0), (-1, 0, 0))):
            for left, right in ((a, b), (b, a)):
                g = self.checked(left, right, max_step=0.037)
                self.assertEqual(Counter(n.kind for n in g.nodes), {"branch": 1, "boundary": 4})
                self.assertEqual(len(g.nodes[0].continuations), 2)
                self.assertFalse(g.singular.unresolved)
                self.assertEqual(list(map(len, g.paths())), [2, 2])
                for path in g.paths():
                    spans = np.vstack(list(coordinates(path, g)))
                    assert_allclose(sorted(np.ptp(spans, axis=0)), [0, 0, 1], atol=1e-10)
        a.set_control_point(0, (0, 0, 7))
        assert_allclose(g.nodes[0].contact.second.point, [0.287, 0.621, 0], atol=1e-12)

    def test_two_nodes_joined_only_once(self):
        g = self.checked(double(), plane(), isolate=True)
        self.assertEqual(len(g.edges), 7)
        self.assertEqual(sum(n.degree == 4 for n in g.nodes), 2)
        self.assertEqual(sorted(map(len, g.paths())), [2, 2, 3])
        (bridge,) = [e for e in g.edges if g.nodes[e.start].degree == g.nodes[e.end].degree == 4]
        self.assertNotEqual(bridge.start, bridge.end)
        (path,) = [path for path in g.paths() if len(path) == 3]
        points = np.vstack(list(coordinates(path, g)))
        assert_allclose(points[:, 1], 0.39, atol=1e-10)
        self.assertTrue(g.search.unresolved)  # Regular isolation cannot exclude more roots here.

    def test_three_parallel_edges_between_the_same_nodes(self):
        s = graph(lambda u, v: ((u - 0.5) ** 2 + (v - 0.5) ** 2 - 0.32**2) * (u - 0.39), 3)
        g = self.checked(s, plane(), max_depth=6, chord_tolerance=0.0005)
        self.assertEqual(len(g.edges), 5)
        self.assertEqual(sum({e.start, e.end} == {0, 1} for e in g.edges), 3)
        (ring,) = [p for p in g.paths() if len(p) == 2]
        xy = np.vstack(list(coordinates(ring, g)))[:, :2] - 0.5
        assert_allclose(np.linalg.norm(xy, axis=1), 0.32, atol=1e-9)
        winding = np.unwrap(np.arctan2(xy[:, 1], xy[:, 0]))
        self.assertAlmostEqual(abs(winding[-1] - winding[0]), 2 * np.pi)

    def test_figure_eight_has_two_distinct_self_loops(self):
        s = graph(lambda u, v: (v - 0.5) ** 2 + (u - 0.5) ** 2 * ((u - 0.5) ** 2 - 0.36**2), 4)
        g = self.checked(s, plane(), chord_tolerance=0.0003)
        (node,) = g.nodes
        self.assertEqual(node.degree, 4)
        self.assertEqual([(e.start, e.end) for e in g.edges], [(0, 0), (0, 0)])
        (path,) = g.paths()
        a, b = coordinates(path, g)
        self.assertLess((a[:, 0].mean() - 0.5) * (b[:, 0].mean() - 0.5), 0)
        assert_allclose(a[0], b[-1], atol=1e-12)

    def test_branch_and_disconnected_loop_in_one_cell(self):
        s = graph(
            lambda u, v: (u - 0.67) * (v - 0.65) * ((u - 0.2) ** 2 + (v - 0.2) ** 2 - 0.12**2), 3
        )
        g = self.checked(s, plane(), isolate=True, chord_tolerance=0.001)
        self.assertEqual(sorted(map(len, g.paths())), [1, 2, 2])
        (loop,) = [e for e in g.edges if e.start == e.end]
        self.assertEqual(g.nodes[loop.start].kind, "closed")

    def test_smooth_seam_and_branch_on_seam(self):
        for x in (0.6, 1.0):
            s = SplinePanel(
                [[[2 * u, v, (2 * u - x) * (v - 0.41)] for v in (0, 1)] for u in (0, 1)], degree=1
            )
            g = self.checked(strip(), s, isolate=x == 1)
            self.assertEqual(len(g.edges), 4)
            self.assertEqual(g.nodes[0].degree, 4)
            if x == 1:
                self.assertEqual(len(g.singular.points), 2)
            else:
                self.assertEqual(max(len(e.spans) for e in g.edges), 2)

    def test_junctions_in_different_charts_share_one_bridge(self):
        s = double()
        for i, p in s.control_points.items():
            s.set_control_point(i, p * [2, 1, 1])
        g = self.checked(strip(), s, max_depth=6)
        self.assertEqual(len(g.edges), 7)
        (bridge,) = [e for e in g.edges if {e.start, e.end} == {0, 1}]
        first, second = bridge.spans
        a, b = first[-1], second[0]
        self.assertEqual({a.first.chart, b.first.chart}, {0, 1})
        self.assertEqual({a.first.uv[0], b.first.uv[0]}, {0, 1})
        assert_allclose(a.second.uv, b.second.uv, atol=1e-12, rtol=0)

    def test_junction_at_mesh_vertex(self):
        s = SplineMesh(
            [(i / 2, j / 2, 0) for j in range(3) for i in range(3)],
            [(i, i + 1, i + 4, i + 3) for i in (0, 1, 3, 4)],
        )
        g = self.checked(s, graph(lambda u, v: (u - 0.5) ** 2 - (v - 0.5) ** 2, 2))
        self.assertEqual(len(g.singular.points), 4)
        self.assertEqual(g.nodes[0].degree, 4)
        self.assertEqual({e.spans[0][0].first.chart for e in g.edges}, set(range(4)))

    def test_boundary_junction_and_crease_barrier(self):
        g = self.checked(graph(lambda u, v: u * (v - 0.43), 1), plane())
        self.assertEqual(g.nodes[0].degree, 3)
        self.assertEqual(sorted(map(len, g.paths())), [1, 2])
        s = mixed()
        h = s.set_crease(1, 2)
        s.set_control_point(h, s.control_points[h] + [0, 0, 0.08])
        g = self.checked(s, cut(0.35), chord_tolerance=0.001)
        (fold,) = [n for n in g.nodes if n.kind == "crease"]
        self.assertEqual(fold.degree, 2)
        self.assertFalse(fold.continuations)
        self.assertEqual(len(g.paths()), 2)

    def test_regular_multichart_loop(self):
        g = self.checked(cube(), plane((0, 0, 0.5)), chord_tolerance=0.001)
        (node,) = g.nodes
        self.assertEqual((node.kind, node.degree), ("closed", 2))
        (edge,) = g.edges
        self.assertEqual(len({s[0].first.chart for s in edge.spans}), 4)

    def test_same_world_position_distinct_uv_pairs_and_self_query(self):
        xy = [(0, 0), (1, 0), (1, 1), (0, 1)]
        flat = [(u, v, 0) for u, v in xy]
        bent = [(u, v, (u - 0.287) * (v - 0.621)) for u, v in xy]
        faces = [(0, 1, 2, 3), (4, 5, 6, 7)]
        g = self.checked(SplineMesh(flat * 2, faces), saddle())
        self.assertEqual(len(g.edges), 8)
        self.assertEqual({n.contact.first.chart for n in g.nodes if n.degree == 4}, {0, 1})
        g = self.checked(SplineMesh(flat + bent, faces))
        self.assertEqual(len(g.edges), 4)
        self.assertEqual(len(g.paths()), 2)

    def test_isolated_and_shared_area(self):
        g = self.checked(bowl(0), plane())
        self.assertEqual([(n.kind, n.degree) for n in g.nodes], [("isolated", 0)])
        self.assertFalse(g.paths())
        for b in (plane(), plane((0.5, -0.25, 0), (0.75, 0.75, 0), (-0.75, 0.75, 0))):
            g = self.checked(plane(), b)
            self.assertFalse(g.nodes or g.edges)
            self.assertEqual(len(g.singular.regions), 1)

    def test_unresolved_bridge_does_not_discard_six_exterior_rays(self):
        gap = 0.0005
        s = graph(lambda u, v: (u - 0.5) * (u - 0.5 - gap) * (v - 0.32), 2)
        g = intersection_graph(s, plane(), tolerance=1e-11)
        # Along the bridge the normal sine is at most gap**2/4, below
        # the regular marcher's direction threshold even at the midpoint.
        self.assertEqual(len(g.edges), 6)
        self.assertEqual([n.degree for n in g.nodes if n.kind == "branch"], [3, 3])
        self.assertEqual([i.reason for i in g.issues], ["unresolved", "unresolved"])
        self.assertTrue(g.singular.unresolved)

    def test_inconclusive_reports_and_arguments(self):
        s = graph(lambda u, v: (u - 0.5) ** 2, 2)
        g = intersection_graph(s, plane())
        self.assertTrue(g.singular.unresolved and g.issues)
        self.assertFalse(g.edges)
        g = intersection_graph(saddle(), plane(), max_pairs=0)
        self.assertTrue(g.search.truncated and g.singular.truncated)
        g = intersection_graph(saddle(), plane(), max_steps=1)
        self.assertIn("step_limit", {q.reason for q in g.issues})
        self.assertTrue(
            all(
                len(span) == 2
                for e in g.edges
                if g.nodes[e.start].kind == "branch"
                for span in e.spans
            )
        )
        for arg in (
            "tolerance",
            "chord_tolerance",
            "max_step",
            "max_steps",
            "max_depth",
            "max_pairs",
        ):
            with self.assertRaises(ValueError):
                intersection_graph(s, plane(), **{arg: -1})
        with self.assertRaises(TypeError):
            intersection_graph(s, plane(), isolate=1)
