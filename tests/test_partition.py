"""Face walks, native UV winding, chart gluing and conservative failures."""

import unittest
from collections import Counter
from dataclasses import replace
from itertools import pairwise

import numpy as np
from numpy.testing import assert_allclose

from mesh_surf import SplineMesh, SplinePanel, intersection_graph, surface_regions

if __package__:
    from .test_g2 import cube
    from .test_isolation import graph, rings
    from .test_singular import saddle
    from .test_spatial import bowl, mixed, plane
    from .test_tracing import cut, strip
else:
    from test_g2 import cube
    from test_isolation import graph, rings
    from test_singular import saddle
    from test_spatial import bowl, mixed, plane
    from test_tracing import cut, strip


def signed(ring):
    p = np.subtract(ring, ring[0])
    x, y = p.T
    return 0.5 * (x @ np.roll(y, -1) - y @ np.roll(x, -1))


def cylinder():
    xy = [(0, 0), (1, 0), (1, 1), (0, 1)]
    return SplineMesh(
        [(x, y, z) for x, y in xy for z in range(2)],
        [(i, (i + 2) % 8, (i + 3) % 8, i + 1) for i in (0, 2, 4, 6)],
    )


class PartitionTests(unittest.TestCase):
    def checked(self, s, g, count, side="first"):
        r = surface_regions(s, g, side=side)
        self.assertFalse(r.issues)
        self.assertEqual(len(r.regions), count)
        if isinstance(s, SplinePanel):
            a, b, c, d = s.domain
            expected = {None: (b - a) * (d - c)}
        else:
            expected = {i: 1 for i in range(len(s._topology.faces))}
        totals = Counter()
        for region in r.regions:
            self.assertGreater(region.uv_area, 0)
            for piece in region.pieces:
                for ring in (piece.outer, *piece.holes):
                    self.assertEqual(ring[0], ring[-1])
                    self.assertEqual(len(set(ring)), len(ring) - 1)
                    self.assertGreater((1 if ring is piece.outer else -1) * signed(ring), 0)
                totals[piece.chart] += piece.uv_area
            for loop in region.loops:
                for x, y in pairwise((*loop.spans, loop.spans[0])):

                    def xyz(span, i):
                        args = () if span.chart is None else (span.chart,)
                        return s.point(*args, *span.uv[i])

                    assert_allclose(xyz(x, -1), xyz(y, 0), atol=1e-11, rtol=0)
                    self.assertGreaterEqual(len(x.uv), 2)
                    if x.edge is None:
                        self.assertIsNone(x.side)
                        self.assertIsNone(x.forward)
                    else:
                        self.assertIn(x.side, ("first", "second"))
                        self.assertIn(x.edge, range(len(g.edges)))
                if loop.signed_uv_area is not None and loop.kind != "boundary":
                    self.assertEqual(loop.signed_uv_area > 0, loop.kind == "outer")
        self.assertEqual(totals.keys(), expected.keys())
        for k, value in expected.items():
            self.assertAlmostEqual(totals[k], value, places=12)
        return r

    def test_saddle_partitions_both_sheets_and_reverses_normal(self):
        s = saddle()
        p = plane((1, 0, 0), (-1, 0, 0))
        g = intersection_graph(s, p)
        for surface, side, x in ((s, "first", 0.287), (p, "second", 0.713)):
            r = self.checked(surface, g, 4, side)
            self.assertEqual(len(r.locate(x, 0.621)), 4)
            self.assertEqual(len(r.locate(x, 0.3)), 2)
            (i,) = r.locate(0.2, 0.3)
            self.assertAlmostEqual(r.regions[i].uv_area, x * 0.621)
            directions = Counter(
                (span.edge, span.forward)
                for region in r.regions
                for span in region.outer.spans
                if span.edge is not None
            )
            self.assertEqual(
                directions, Counter((edge, sign) for edge in range(4) for sign in (True, False))
            )

    def test_nested_holes_and_boundary_queries(self):
        p = plane()
        s = rings((0.44, 0.52, 0.09), (0.44, 0.52, 0.32))
        g = intersection_graph(p, s, isolate=True, max_depth=8)
        r = self.checked(p, g, 3)
        small, band, outside = [r.locate(x, 0.52)[0] for x in (0.44, 0.6, 0.9)]
        self.assertEqual(len({small, band, outside}), 3)
        self.assertFalse(r.regions[small].holes)
        self.assertEqual(len(r.regions[band].holes), 1)
        self.assertEqual(len(r.regions[outside].holes), 1)
        for region in r.regions:
            self.assertAlmostEqual(sum(l.signed_uv_area for l in region.loops), region.uv_area)
        self.assertAlmostEqual(r.regions[band].uv_area, np.pi * (0.32**2 - 0.09**2), delta=0.0002)
        (hole,) = r.regions[band].holes
        self.assertEqual(set(r.locate(*hole.spans[0].uv[0])), {small, band})
        self.assertFalse(r.locate(-0.01, 0.4))

    def test_figure_eight_splits_pinched_exterior(self):
        s = graph(lambda u, v: (v - 0.5) ** 2 + (u - 0.5) ** 2 * ((u - 0.5) ** 2 - 0.36**2), 4)
        g = intersection_graph(s, plane(), chord_tolerance=0.0002)
        self.assertEqual(len(g.paths()), 1)
        r = self.checked(s, g, 3)
        self.assertEqual(len(r.locate(0.5, 0.5)), 3)
        (outside,) = r.locate(0.1, 0.1)
        self.assertEqual(len(r.regions[outside].holes), 2)
        self.assertTrue(all(l.simple for l in r.regions[outside].loops))
        self.assertNotEqual(r.locate(0.32, 0.5), r.locate(0.68, 0.5))

    def test_native_knot_units(self):
        s = SplinePanel(
            [[[u, v, 0] for v in (0, 1)] for u in (0, 1)],
            degree=1,
            knots=([-5, -5, 3, 3], [4, 4, 4.001, 4.001]),
        )
        r = self.checked(s, intersection_graph(s, cut(0.3)), 2)
        (i,) = r.locate(0, 4.0001)
        self.assertAlmostEqual(r.regions[i].uv_area, 0.0024)
        self.assertEqual(len(r.locate(0, 4.0003)), 2)

    def test_hole_across_seam_and_chart_local_spans(self):
        s = strip()
        p = graph(lambda u, v: 4 * (u - 0.5) ** 2 + (v - 0.53) ** 2 - 0.3**2, 2)
        for i, x in p.control_points.items():
            p.set_control_point(i, x * [2, 1, 1])
        r = self.checked(s, intersection_graph(s, p), 2)
        (out,) = r.locate(0, 0.3, chart=0)
        (inner,) = r.locate(1, 0.53, chart=0)
        self.assertEqual(r.locate(0, 0.53, chart=1), (inner,))
        self.assertAlmostEqual(r.regions[inner].uv_area, 0.09 * np.pi, delta=0.0002)
        (hole,) = r.regions[out].holes
        self.assertEqual({span.chart for span in hole.spans}, {0, 1})
        self.assertIsNone(hole.signed_uv_area)
        self.assertFalse(any(p.holes for p in r.regions[out].pieces))

    def test_cut_along_seam_and_along_external_boundary(self):
        s = strip()
        for x, count in ((1, 2), (0, 1)):
            tool = plane((x, 0, -0.5), (0, 1, 0), (0, 0, 1))
            r = self.checked(s, intersection_graph(s, tool), count)
            if x:
                self.assertEqual(r.locate(1, 0.6, chart=0), r.locate(0, 0.6, chart=1))
                self.assertEqual(len(r.locate(1, 0.6, chart=0)), 2)
                self.assertEqual([f.uv_area for f in r.regions], [1, 1])

    def test_four_charts_at_one_junction(self):
        s = SplineMesh(
            [(i / 2, j / 2, 0) for j in range(3) for i in range(3)],
            [(i, i + 1, i + 4, i + 3) for i in (0, 1, 3, 4)],
        )
        p = graph(lambda u, v: (u - 0.5) ** 2 - (v - 0.5) ** 2, 2)
        r = self.checked(s, intersection_graph(s, p), 4)
        self.assertEqual(len(r.locate(1, 1, chart=0)), 4)
        for region in r.regions:
            self.assertEqual(len(region.pieces), 2)
            self.assertAlmostEqual(region.uv_area, 1)

    def test_mixed_cage_and_crease(self):
        s = mixed()
        for sharp in (False, True):
            if sharp:
                h = s.set_crease(1, 2)
                s.set_control_point(h, s.control_points[h] + [0, 0, 0.08])
            g = intersection_graph(s, cut(0.35), chord_tolerance=0.001)
            self.assertEqual(len(g.edges), 1 + int(sharp))
            r = self.checked(s, g, 2)
            for region in r.regions:
                charts = {p.chart for p in region.pieces}
                self.assertTrue(all(charts.intersection(s.charts(f)) for f in (0, 1)))

    def test_closed_cage_and_nonseparating_cut(self):
        s = cube()
        r = self.checked(s, intersection_graph(s, plane((0, 0, -1))), 1)
        self.assertFalse(r.regions[0].loops)
        r = self.checked(s, intersection_graph(s, plane((0, 0, 0.5)), chord_tolerance=0.001), 2)
        for region in r.regions:
            self.assertIsNone(region.outer)
            (loop,) = region.loops
            self.assertEqual(loop.kind, "boundary")
            self.assertEqual(len(loop.spans), 4)
        s = cylinder()
        g = intersection_graph(s, plane((0.5, 0, 0), (0, 0.45, 0), (0, 0, 1)))
        (region,) = self.checked(s, g, 1).regions
        (loop,) = region.loops
        self.assertFalse(loop.simple)
        self.assertEqual({p.forward for p in loop.spans if p.edge is not None}, {True, False})

    def test_both_self_preimages(self):
        curve = zip((0.25, -1 / 12, -1 / 12, 0.25), (-3 / 32, 13 / 96, -13 / 96, 3 / 32))
        s = SplinePanel([[[x, y, z] for y in (0, 0.25)] for x, z in curve], degree=(3, 1))
        g = intersection_graph(s, isolate=True)
        r = self.checked(s, g, 3, "both")
        assert_allclose(sorted(p.uv_area for p in r.regions), [0.25, 0.25, 0.5], atol=1e-11)
        self.checked(s, g, 2, "first")

    def test_isolated_contact_and_disjoint_components(self):
        s = plane()
        self.checked(s, intersection_graph(s, bowl(0)), 1)
        xy = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
        mesh = SplineMesh(xy * 2, [(0, 1, 2, 3), (4, 5, 6, 7)])
        r = self.checked(mesh, intersection_graph(mesh, cut(0.35)), 4)
        self.assertNotEqual(r.locate(0.5, 0.1, chart=0), r.locate(0.5, 0.1, chart=1))

    def test_unsupported_or_incomplete_graphs(self):
        p = plane()
        short = plane((0.2, 0.3, -1), (0.6, 0, 0), (0, 0, 2))
        for g, reason in (
            (intersection_graph(p, short), "open_cut"),
            (intersection_graph(p, plane()), "coincident"),
            (intersection_graph(p, cut(0.43), max_pairs=0), "search_truncated"),
            (intersection_graph(p, cut(0.43), max_steps=1), "trace"),
        ):
            result = surface_regions(p, g)
            self.assertFalse(result.regions)
            self.assertIn(reason, {i.reason for i in result.issues})
        g = intersection_graph(p, saddle(), isolate=True)
        result = surface_regions(p, g)
        self.assertEqual(len(result.regions), 4)
        self.assertIn("search_unresolved", {i.reason for i in result.issues})

    def test_unregistered_crossings_and_overlaps(self):
        p = plane()
        a = intersection_graph(p, cut(0.39))
        b = intersection_graph(p, plane((0.31, 0, -1), (0, 1, 0), (0, 0, 2)))
        for extra, reason in ((b, "crossing"), (a, "overlap")):
            # Combine two edges without splitting at their common point.
            r = surface_regions(p, replace(a, edges=a.edges + extra.edges))
            self.assertFalse(r.regions)
            self.assertEqual(r.issues[0].reason, reason)

    def test_stale_graph_and_arguments(self):
        s = saddle()
        g = intersection_graph(s, plane())
        for kw in ({"side": "wrong"}, {"tolerance": 0}, {"tolerance": np.nan}):
            with self.assertRaises(ValueError):
                surface_regions(s, g, **kw)
        with self.assertRaises(TypeError):
            surface_regions(s, object())
        with self.assertRaises(TypeError):
            surface_regions(object(), g)
        s.set_control_point(0, [0.1, 0.1, 0.7])
        with self.assertRaisesRegex(ValueError, "no longer match"):
            surface_regions(s, g)
