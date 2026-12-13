"""Paired UV trace bounds, with analytic extrema and graph-order diagnostics."""

import unittest
from dataclasses import replace
from itertools import pairwise

import numpy as np
from numpy.testing import assert_allclose

from mesh_surf import SplinePanel, intersection_graph, synchronize_trims
from mesh_surf._paired import measure, samples
from mesh_surf._seam_bounds import SeamBounds

if __package__:
    from .test_isolation import graph
    from .test_singular import saddle
    from .test_spatial import plane, sheet
    from .test_sync import views, wall
    from .test_tracing import strip
else:
    from test_isolation import graph
    from test_singular import saddle
    from test_spatial import plane, sheet
    from test_sync import views, wall
    from test_tracing import strip


def enclosures(surfaces, charts, paths, tolerance):
    bounds = SeamBounds(surfaces)
    values = [
        samples(s, None if c == -1 else c, path[:, 0], path[:, 1], frame=bounds.frame)
        for s, c, path in zip(surfaces, charts, paths, strict=True)
    ]
    gap, error, start, end = measure(*values)
    endpoints = np.stack((start, end), axis=1)
    upper, measured, _ = bounds.enclose(
        charts, paths, gap, error, endpoints, (tolerance, tolerance)
    )
    return upper, measured, endpoints + bounds.frame


def quintic_pair():
    x = (0, 14 / 64, 23 / 64, 41 / 64, 50 / 64, 1)
    a = SplinePanel([[[u, v, 0] for v in (0, 1)] for u in x], degree=(5, 1))
    b = SplinePanel([[[u, 0.5, z] for z in (-0.5, 0.5)] for u in x], degree=(5, 1))
    g = intersection_graph(a, b, chord_tolerance=0.005)
    return views(a, b, g, (0.2, 0.1), (0.2, 0.7))


def cut(k, reverse=False):
    a, b = plane(), wall(k)
    x, y = (0.2, 0.1), (0.2, 0.7)
    if reverse:
        a, b, x, y = b, a, y, x
    return views(a, b, intersection_graph(a, b, chord_tolerance=0.005), x, y)


def true_gaps(span, k, reverse):
    """Stationary point where the wall speed equals the plane slope."""
    sites = [(p.second, p.first) if reverse else (p.first, p.second) for p in span]
    u, s = np.array([(a.uv[0], b.uv[0]) for a, b in sites]).T
    slope = np.diff(u) / np.diff(s)
    root = (np.sqrt(k / slope) - 1) / (k - 1)
    lo, hi = np.minimum(s[1:], s[:-1]), np.maximum(s[1:], s[:-1])
    z = np.stack((lo, np.clip(root, lo, hi), hi))
    return np.abs(k * z / (1 + (k - 1) * z) - (u[:-1] + slope * (z - s[:-1]))).max(axis=0)


def one_chord():
    # x(s) = s + s(s-1/4)(s-1/2)(s-3/4)(s-1). Every quarter probe agrees.
    x = (0, 14 / 64, 23 / 64, 41 / 64, 50 / 64, 1)
    a = plane()
    b = SplinePanel([[[u, 0.4, z] for z in (-0.5, 0.5)] for u in x], degree=(5, 1))
    g = intersection_graph(a, b)
    (edge,) = g.edges
    (span,) = edge.spans
    g = replace(g, edges=(replace(edge, spans=((span[0], span[-1]),)),))
    return views(a, b, g, (0.2, 0.1), (0.2, 0.7))


class SeamBoundTests(unittest.TestCase):
    def checked(self, pair, gap=0.004533, chord=0.02, **options):
        result = synchronize_trims(
            *pair, bounded=True, gap_tolerance=gap, chord_tolerance=chord, **options
        )
        self.assertFalse(result.issues)
        self.assertIs(result.first.vertices, result.second.vertices)
        self.assertLessEqual(result.first.error_bound, chord)
        self.assertLessEqual(result.second.error_bound, chord)
        self.assertEqual(result.gap_bound, max(s.gap_bound for s in result.seams))
        self.assertLessEqual(result.gap_bound, gap)
        self.assertEqual(result.chord_bound, max(s.chord_bound for s in result.seams))
        self.assertLessEqual(result.max_chord_error, result.chord_bound)
        self.assertLessEqual(result.chord_bound, chord)
        for seam in result.seams:
            self.assertIsInstance(seam.chord_bounds, tuple)
            self.assertEqual(len(seam.chord_bounds), len(seam.vertices) - 1)
            self.assertEqual(seam.chord_bound, max(seam.chord_bounds))
            self.assertLessEqual(seam.max_chord_error, seam.chord_bound)
            self.assertIsInstance(seam.gap_bounds, tuple)
            self.assertEqual(len(seam.gap_bounds), len(seam.vertices) - 1)
            self.assertEqual(seam.gap_bound, max(seam.gap_bounds))
            self.assertLessEqual(seam.max_gap, seam.gap_bound)
        return result

    def test_missed_peak_is_refined_and_reported_in_graph_order(self):
        pair = cut(3)
        r = synchronize_trims(*pair, gap_tolerance=0.004533, chord_tolerance=0.02)
        self.assertFalse(r.issues)
        (s,) = r.seams
        self.assertIsNone(s.chord_bounds)
        self.assertIsNone(s.chord_bound)
        self.assertIsNone(r.chord_bound)
        self.assertGreater(r.max_chord_error, 0)
        self.assertIsNone(s.gap_bounds)
        self.assertIsNone(s.gap_bound)
        self.assertIsNone(r.gap_bound)
        peaks = true_gaps(s.spans[0], 3, False)
        self.assertLess(r.max_gap, 0.004533)
        self.assertGreater(peaks.max(), 0.004533)
        before = pair[0]._report._graph
        bounded = self.checked(pair)
        (seam,) = bounded.seams
        self.assertEqual(len(seam.vertices), len(s.vertices) + 1)
        self.assertIs(pair[0]._report._graph, before)
        self.assertIsNot(bounded.views[0]._report._graph, before)
        self.assertTrue(np.all(true_gaps(seam.spans[0], 3, False) <= seam.gap_bounds))
        self.assertEqual(self.checked(bounded.views).seams, bounded.seams)

    def test_segment_and_depth_limits_when_every_probe_passes(self):
        pair = cut(3)
        target = 0.004535
        for opts, reason in (
            ({"max_segments": 11}, "segment_limit"),
            ({"max_depth": 0}, "depth_limit"),
        ):
            r = synchronize_trims(
                *pair, bounded=True, gap_tolerance=target, chord_tolerance=0.02, **opts
            )
            (issue,) = r.issues
            self.assertEqual(issue.reason, reason)
            self.assertEqual(issue.edge, 0)
            self.assertLess(issue.gap, target)
            self.assertGreater(issue.gap_bound, target)
            actual = true_gaps(pair[0]._report._graph.edges[0].spans[0], 3, False)[issue.chord]
            self.assertGreater(actual, target)
            self.assertGreaterEqual(issue.gap_bound, actual)
            self.assertIsNone(r.gap_bound)
            self.assertIsNone(r.first)
            self.assertIsNone(r.second)
            self.assertFalse(r.views or r.seams)
        self.checked(pair, gap=target, max_segments=12)

    def test_tighter_enclosure_avoids_unnecessary_graph_edit(self):
        pair = cut(3)
        r = self.checked(pair, gap=0.00454, max_segments=11)
        self.assertIs(r.views[0], pair[0])
        (seam,) = r.seams
        self.assertEqual(len(seam.gap_bounds), 11)
        self.assertTrue(np.all(true_gaps(seam.spans[0], 3, False) <= seam.gap_bounds))

    def test_both_operand_orders_and_weight_ratios(self):
        for k in (0.35, 1.2, 5.0):
            for reverse in (False, True):
                r = self.checked(cut(k, reverse), gap=0.0003)
                (seam,) = r.seams
                exact = true_gaps(seam.spans[0], k, reverse)
                self.assertTrue(np.all(exact <= seam.gap_bounds))

    def test_quintic_zero_at_all_initial_probes(self):
        pair = one_chord()
        sampled = synchronize_trims(*pair, gap_tolerance=0.001, chord_tolerance=0.05)
        self.assertLess(sampled.max_gap, 1e-13)
        self.assertEqual(len(sampled.seams[0].vertices), 2)
        r = self.checked(pair, gap=0.001, chord=0.05)
        self.assertGreater(len(r.seams[0].vertices), 2)
        self.dense(r)

    def test_equal_traces_can_miss_the_straight_chord(self):
        pair = quintic_pair()
        target = 0.001677
        for opts, reason in (
            ({"max_segments": 8}, "segment_limit"),
            ({"max_depth": 0}, "depth_limit"),
        ):
            r = synchronize_trims(*pair, bounded=True, chord_tolerance=target, **opts)
            (issue,) = r.issues
            self.assertEqual(issue.reason, reason)
            self.assertEqual((issue.edge, issue.chord), (0, 0))
            self.assertLess(issue.gap, 1e-13)
            self.assertLess(issue.gap_bound, 0.0001)
            self.assertLess(issue.error, target)
            self.assertGreater(issue.chord_bound, 0.001677267)
            self.assertIsNone(r.chord_bound)
            self.assertIsNone(r.max_chord_error)
            self.assertIsNone(r.first)
            self.assertIsNone(r.second)

    def test_long_interior_diagonal_after_a_shared_split(self):
        pair = quintic_pair()
        target = 0.001665
        result = self.checked(pair, gap=0.0001, chord=target, max_depth=4, max_segments=10)
        (seam,) = result.seams
        self.assertEqual(len(seam.chord_bounds), 10)
        self.dense(result)
        # Check both meshes still expose exactly the same ten rim segments.
        rim = {tuple(sorted(edge)) for edge in pairwise(seam.vertices)}
        for mesh in (result.first, result.second):
            self.assertTrue(rim <= {tuple(sorted(edge)) for edge in mesh.boundary_edges})
        limited = synchronize_trims(*pair, bounded=True, chord_tolerance=target, max_triangles=20)
        self.assertEqual(limited.issues[0].reason, "mesh_limit")
        self.assertIsNone(limited.first)
        self.assertIsNone(limited.second)

    def test_seam_triangle_bounds_keep_the_eight_valid_segments(self):
        pair = quintic_pair()
        graph = pair[0]._report._graph
        for target in (0.002, 0.001679):
            with self.subTest(target=target):
                result = self.checked(pair, gap=0.0001, chord=target, max_segments=8, max_depth=6)
                self.assertIs(result.views[0]._report._graph, graph)
                self.assertEqual(len(result.seams[0].chord_bounds), 8)
                self.assertGreaterEqual(result.first.error_bound, 0.001677267)
                self.assertGreaterEqual(result.second.error_bound, 0.001677267)
                self.dense(result)

    def test_two_short_edges_can_also_stall(self):
        result = self.checked(quintic_pair(), gap=0.0001, chord=0.0001)
        self.dense(result)

    def test_fixed_axis_on_knot_and_tangent_jump_between_probes(self):
        a = plane()
        # All cells are affine. Dropping the derivative jump gives zero.
        b = SplinePanel(
            [[[x, y, 0] for y in (0, 0.5, 1)] for x in (0, 0.125, 0.22, 0.25, 1)],
            degree=1,
            knots=([0, 0, 0.125, 0.1875, 0.25, 1, 1], [0, 0, 0.5, 1, 1]),
        )
        uv = np.array([[[0.0, y], [1.0, y]] for y in (0.0, 0.5, 1.0)])
        upper, measured, _ = enclosures((a, b), (-1, -1), (uv, uv), 0.1)
        assert_allclose(measured, 0, atol=1e-15)
        self.assertTrue(np.all(upper >= 0.22 - 0.1875))

    def dense(self, result):
        for seam in result.seams:
            checks = []
            errors = []
            vertices = result.first.vertices[list(seam.vertices)]
            for span in seam.spans:
                xyz = []
                for view, side in zip(result.views, ("first", "second"), strict=True):
                    sites = [getattr(site, side) for site in span]
                    uv = np.array([s.uv for s in sites])
                    chart = sites[0].chart
                    t = np.linspace(0, 1, 129)[None, :, None]
                    path = (1 - t) * uv[:-1, None] + t * uv[1:, None]
                    args = () if chart is None else (chart,)
                    xyz.append(view.surface.point(*args, *path.transpose(2, 0, 1)))
                ids = slice(len(checks), len(checks) + len(span))
                edge = vertices[ids]
                line = (1 - t) * edge[:-1, None] + t * edge[1:, None]
                errors.extend(np.linalg.norm(np.stack(xyz) - line, axis=-1).max(axis=(0, 2)))
                checks.extend(np.linalg.norm(xyz[0] - xyz[1], axis=2).max(axis=1))
            self.assertTrue(np.all(np.asarray(errors) <= seam.chord_bounds))
            self.assertTrue(np.all(np.asarray(checks) <= seam.gap_bounds))

    def test_closed_multi_chart_seam_and_branch(self):
        s = strip()
        p = graph(lambda u, v: 4 * (u - 0.5) ** 2 + (v - 0.53) ** 2 - 0.3**2, 2)
        for i, x in p.control_points.items():
            p.set_control_point(i, x * [2, 1, 1])
        g = intersection_graph(s, p, chord_tolerance=0.005)
        r = self.checked(views(s, p, g, (0, 0, 0.2), (0.5, 0.53)), gap=0.0005, chord=0.005)
        (edge,) = r.seams
        self.assertEqual(edge.vertices[0], edge.vertices[-1])
        self.assertGreater(len(edge.spans), 1)
        self.dense(r)
        a, b = saddle(), plane()
        r = self.checked(views(a, b, intersection_graph(a, b), (0.1, 0.1), (0.1, 0.1)))
        self.assertEqual(len(r.seams), 2)
        self.dense(r)

    def test_opposite_banks_on_existing_seam(self):
        a, b = strip(), plane((1, 0, -0.5), (0, 1, 0), (0, 0, 1))
        g = intersection_graph(a, b)
        for chart in (0, 1):
            r = self.checked(views(a, b, g, (chart, 0.5, 0.5), (0.2, 0.1)), gap=1e-10)
            self.assertEqual(set(r.first.charts), {chart})
            self.assertLess(r.gap_bound, 1e-10)

    def test_world_offset_preserves_decision(self):
        for offset in (0.0, 2.0**40):
            a = plane((offset, offset, offset))
            b = SplinePanel(
                [[[offset + u, offset + 0.5, offset + v - 0.5] for v in (0, 1)] for u in (0, 1)],
                weights=[[1, 1], [3, 3]],
                degree=1,
            )
            r = self.checked(
                views(a, b, intersection_graph(a, b, tolerance=1e-12), (0.2, 0.1), (0.2, 0.7))
            )
            (seam,) = r.seams
            self.assertEqual(len(seam.gap_bounds), 12)
            self.assertTrue(np.all(true_gaps(seam.spans[0], 3, False) <= seam.gap_bounds))

    def test_batched_local_edits_against_independent_dense_samples(self):
        a, b = sheet(), sheet()
        handle = a.insert_face_point(0)
        a.set_control_point(handle, a.control_points[handle] + [0, 0, 0.45])
        a.set_weight(handle, 1.25)
        # Include both signs of motion, crossings of half cells, and a
        # partial final batch. The flat second surface matches the XY cage.
        rng = np.random.default_rng(638)
        uv = rng.uniform(0.1, 0.9, size=(1031, 2, 2))
        uv[:, 1] = uv[:, 0] + 0.3 * (uv[:, 1] - uv[:, 0])
        upper, measured, endpoints = enclosures((a, b), (0, 0), (uv, uv), 0.005)
        t = np.linspace(0, 1, 45)[None, :, None]
        path = (1 - t) * uv[:, :1] + t * uv[:, 1:]
        args = (0, *path.transpose(2, 0, 1))
        x, y = a.point(*args), b.point(*args)
        dense = np.linalg.norm(x - y, axis=2)
        line = (1 - t) * endpoints[:, :1] + t * endpoints[:, 1:]
        for points in (x, y):
            self.assertTrue(
                (upper[:, 1] >= np.linalg.norm(points - line, axis=2).max(axis=1)).all()
            )
        self.assertTrue(np.isfinite(upper).all())
        self.assertTrue((upper[:, 0] >= dense.max(axis=1)).all())
        self.assertTrue((upper >= measured).all())

    def test_translated_native_parameters_need_the_endpoint_enclosure(self):
        start = 2.0**45
        a = plane()
        b = SplinePanel(
            [[[x, y, 0] for y in (0, 1)] for x in (0, 1)],
            degree=1,
            weights=[[1, 1], [3, 3]],
            knots=([start, start, start + 1, start + 1], [0, 0, 1, 1]),
        )
        spans = np.array([[[0.0, 0.5], [0.5, 0.5]]])
        other = np.array([[[start, 0.5], [start + 0.25, 0.5]]])
        upper, _, _ = enclosures((a, b), (-1, -1), (spans, other), 0.2)
        # x(s)=3s/(1+2s) and x_plane=2s.
        s = (np.sqrt(1.5) - 1) / 2
        self.assertGreaterEqual(upper[0, 0], 3 * s / (1 + 2 * s) - 2 * s)

    def test_insufficient_precision_withholds_both_meshes(self):
        r = synchronize_trims(*cut(1), gap_tolerance=1e-14, bounded=True)
        (issue,) = r.issues
        self.assertEqual(issue.reason, "bound_precision")
        self.assertLess(issue.gap, 1e-14)
        self.assertGreater(issue.gap_bound, 1e-14)
        self.assertIsNone(r.first)
        self.assertIsNone(r.second)
