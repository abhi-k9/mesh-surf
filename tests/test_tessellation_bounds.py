"""Conservative tessellation checks against independent continuous and dense references."""

import unittest

import numpy as np
from numpy.testing import assert_array_equal

from mesh_surf import (
    SplinePanel,
    TrimmedSurface,
    assemble_shell,
    intersection_graph,
    synchronize_trims,
)
from mesh_surf._tessellate import _mark_edges
from mesh_surf._tessellation_bounds import _LEVELS, TessellationBounds

if __package__:
    from .test_spatial import bowl, plane, sheet
    from .test_sync import views, wall
    from .test_tessellation_precision import OFFSET, H, arch, mixed
    from .test_trim import partition, whole
else:
    from test_spatial import bowl, plane, sheet
    from test_sync import views, wall
    from test_tessellation_precision import OFFSET, H, arch, mixed
    from test_trim import partition, whole


def cubic():
    # z = 3u(1-u)(1-2u), zero at all three edge midpoints.
    net = [[[i / 3, y, z] for y in (0, 1)] for i, z in enumerate((0, 1, -1, 0))]
    return SplinePanel(net, degree=(3, 1))


def peaks(mesh, offset, rise):
    """Exact maximum over each triangle for z/H = 2 A u (1-u)."""
    u = mesh.uv[..., 0]
    xyz = (mesh.vertices[mesh.triangles] - offset) / H
    assert_array_equal(xyz[..., :2], 96 * mesh.uv)
    e = 2 * rise * u * (1 - u) - xyz[..., 2]
    delta = np.roll(e, -1, axis=1) - e
    k = 2 * rise * (np.roll(u, -1, axis=1) - u) ** 2
    fraction = np.divide(delta, 2 * k, out=np.zeros_like(e), where=k > 0)
    t = np.clip(0.5 + fraction, 0, 1)
    return np.maximum(np.abs(e), e + t * (delta + k * (1 - t))).max(axis=1) * H


class TessellationBoundTests(unittest.TestCase):
    def check(self, m, tolerance):
        self.assertFalse(m.truncated, m.reason)
        self.assertIsNone(m.reason)
        self.assertEqual(m.error_bounds.shape, (len(m.triangles),))
        self.assertFalse(m.error_bounds.flags.writeable)
        self.assertEqual(m.error_bound, m.error_bounds.max())
        self.assertLessEqual(m.max_error, m.error_bound)
        self.assertLessEqual(m.error_bound, tolerance)

    def dense(self, m, surface, offset=0):
        # Check each individual bound after conforming edge splits and reordering.
        rng = np.random.default_rng(207)
        weights = np.vstack((np.eye(3), rng.dirichlet([1.0, 1.0, 1.0], size=35)))
        for chart in np.unique(m.charts):
            rows = m.charts == chart
            args = () if chart == -1 else (int(chart),)
            uv = weights @ m.uv[rows]
            xyz = weights @ (m.vertices[m.triangles[rows]] - offset)
            exact = surface.point(*args, *uv.transpose(2, 0, 1))
            distances = np.linalg.norm(exact - xyz, axis=2)
            self.assertTrue(np.all(distances.max(axis=1) <= m.error_bounds[rows] + 1e-13))

    def test_single_edge_progress_uses_normalized_chart_angles(self):
        # The angle at C is obtuse only after undoing native scaling.
        uv = np.array([[0, 0], [1, 0], [0.4, 0.2]])
        error = np.array([[0.0, 2.0, 0.0, 0.0]])
        for shift in range(3):
            for scale in ([1.0, 1.0], [0.25, 64.0]):
                row = np.roll(uv, shift, axis=0)[None] * scale
                errors = error.copy()
                errors[0, :3] = np.roll(error[0, :3], shift)
                expected = np.roll([True, True, False], shift)
                assert_array_equal(_mark_edges(row, scale, errors, None, 1.0)[0], expected)
        uv[2] = [0.5, 0.75]
        assert_array_equal(_mark_edges(uv[None], [1, 1], error, None, 1.0)[0], [False, True, False])

    def test_nested_lattice_reuses_samples_and_covers_every_corner(self):
        points = {tuple(w) for w in np.vstack((np.eye(3), 0.5 * (1 - np.eye(3))))}
        for n, weights in _LEVELS.items():
            self.assertTrue((weights >= 0).all())
            self.assertTrue((weights.sum(axis=1) == 1).all())
            self.assertEqual(len(weights) + len(points), (n + 1) * (n + 2) // 2)
            points.update(map(tuple, weights))
            self.assertEqual(len(points), (n + 1) * (n + 2) // 2)
            self.assertTrue((np.mod(np.array(list(points)) * n, 1) == 0).all())

    def test_virtual_checks_use_stored_vertices_and_preserve_hidden_peak(self):
        s = cubic()
        uv = np.array([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]] * 3)
        xyz = s.point(*uv.transpose(2, 0, 1)) - s._origin
        xyz[2, :, 2] += 0.08
        bounds = TessellationBounds(s, np.array([-1]))
        # Two triangles share identical UVs. Only the second requests a
        # tighter enclosure. The last includes a displaced interpolant.
        result = bounds.enclose(-1, uv, xyz, np.zeros((3, 4)), np.array([np.inf, 0.3, 0.3]))
        self.assertGreater(result[0], 0.3)
        self.assertLessEqual(result[1], 0.3)
        self.assertGreaterEqual(result[1], np.sqrt(3) / 6)
        self.assertGreaterEqual(result[2], np.sqrt(3) / 6 + 0.08)

    def test_cubic_false_pass_and_budget_diagnostics(self):
        s = cubic()
        f = whole(s)
        sampled = f.tessellate(chord_tolerance=0.25)
        self.assertFalse(sampled.truncated)
        self.assertIsNone(sampled.error_bound)
        self.assertIsNone(sampled.error_bounds)
        self.assertAlmostEqual(sampled.max_error, 2 / 9)
        for opts, reason in (
            ({"max_depth": 0}, "depth_limit"),
            ({"max_triangles": 2}, "triangle_limit"),
        ):
            m = f.tessellate(chord_tolerance=0.25, bounded=True, **opts)
            self.assertTrue(m.truncated)
            self.assertEqual(m.reason, reason)
            self.assertEqual(m.max_error, sampled.max_error)
            self.assertTrue(np.all(m.error_bounds >= np.sqrt(3) / 6))
            with self.assertRaisesRegex(ValueError, "truncated"):
                assemble_shell(m)
        m = f.tessellate(chord_tolerance=0.25, bounded=True)
        self.check(m, 0.25)
        self.assertGreater(len(m.triangles), 2)
        self.dense(m, s)

    def test_five_missed_quadratic_peaks(self):
        for a in (11, 19, 27, 31, 28):
            with self.subTest(rise=a):
                offset, tol = (OFFSET, 0.55 * H) if a == 28 else (2.0**38, H / 8)
                net = [[[48 * i, y, z] for y in (0, 96)] for i, z in enumerate((0, a, 0))]
                f = whole(SplinePanel(offset + H * np.array(net), degree=(2, 1)))
                sampled = f.tessellate(chord_tolerance=tol, max_depth=5)
                self.assertFalse(sampled.truncated)
                self.assertGreater(peaks(sampled, offset, a).max(), tol)
                m = f.tessellate(chord_tolerance=tol, max_depth=5, bounded=True)
                self.assertTrue(np.all(peaks(m, offset, a) <= m.error_bounds))
                if a == 28:
                    self.check(m, tol)
                else:
                    self.assertTrue(m.truncated)
                    self.assertEqual(m.reason, "bound_precision")
                    self.assertEqual(m.max_vertex_error, tol)
                    self.assertGreater(m.error_bound, tol)

    def test_quadratic_and_fixed_precision_floor(self):
        f = whole(arch(OFFSET))
        m = f.tessellate(chord_tolerance=0.51 * H, max_depth=0, bounded=True)
        self.check(m, 0.51 * H)
        self.assertAlmostEqual(m.error_bound / H, 0.5, places=9)
        m = f.tessellate(chord_tolerance=H / 8, bounded=True)
        self.assertEqual(m.reason, "position_precision")
        self.assertGreaterEqual(m.error_bound, m.max_vertex_error)
        m = whole(plane()).tessellate(bounded=True, chord_tolerance=1e-14)
        self.assertTrue(m.truncated)
        self.assertEqual(m.reason, "bound_precision")
        self.assertEqual(len(m.triangles), 2)

    def test_rational_knots_with_different_parametric_speeds(self):
        net = [[[x, y, z] for y in (0, 1)] for x, z in ((0, 0), (0.45, 0.5), (1, 0))]
        s = SplinePanel(
            net,
            degree=1,
            weights=[[1, 1], [2, 2], [1, 1]],
            knots=([-3, -3, 0.3, 4, 4], [1, 1, 1.125, 1.125]),
        )
        m = whole(s).tessellate(chord_tolerance=0.007, bounded=True)
        self.check(m, 0.007)
        self.assertTrue(np.any((m.uv[..., 0].min(axis=1) < 0.3) & (m.uv[..., 0].max(axis=1) > 0.3)))
        self.dense(m, s)

    def test_tangent_jump_cannot_use_one_sided_zero_hessians(self):
        # Two affine cells. Both Hessians vanish but the whole triangle bends.
        net = [[[x, y, z] for y in (0, 1)] for x, z in ((0, 0), (0.5, 1), (1, 0))]
        s = SplinePanel(net, degree=1)
        m = whole(s).tessellate(chord_tolerance=0.9, max_depth=0, bounded=True)
        self.assertTrue(m.truncated)
        self.assertTrue(np.all(m.error_bounds >= 1))
        m = whole(s).tessellate(chord_tolerance=1e-9, bounded=True)
        self.check(m, 1e-9)
        self.assertEqual(len(m.triangles), 6)

    def test_local_knot_and_compact_detail(self):
        for local in (False, True):
            s = sheet()
            if local:
                ids = s.insert_segment(0, "u", 0.39).created
                handle = max(ids, key=lambda i: s.basis(0, 0.625, 0.5).get(i, 0))
            else:
                handle = s.insert_face_point(0)
            s.set_control_point(handle, s.control_points[handle] + [0, 0, 1])
            s.set_weight(handle, 1.2)
            m = whole(s).tessellate(chord_tolerance=0.012, bounded=True)
            self.check(m, 0.012)
            self.dense(m, s)

    def test_rounded_creased_mixed_charts(self):
        m = whole(mixed(OFFSET)).tessellate(chord_tolerance=0.008, bounded=True)
        self.check(m, 0.008)
        self.assertEqual(set(m.charts), set(range(7)))
        self.dense(m, mixed(0), OFFSET)

    def test_hole_and_synchronized_meshes(self):
        s, p = bowl(-0.04), plane()
        g = intersection_graph(s, p, chord_tolerance=0.005)
        pair = views(s, p, g, (0.33, 0.67), (0.33, 0.67))
        report = synchronize_trims(*pair, gap_tolerance=0.0002, chord_tolerance=0.004, bounded=True)
        self.assertFalse(report.issues)
        self.assertIs(report.first.vertices, report.second.vertices)
        for m, surface in ((report.first, s), (report.second, p)):
            self.check(m, 0.004)
            self.dense(m, surface)
        failed = synchronize_trims(
            *pair, gap_tolerance=0.0002, chord_tolerance=0.004, bounded=True, max_triangles=100
        )
        self.assertIsNone(failed.first)
        self.assertIsNone(failed.second)
        self.assertEqual(failed.issues[0].reason, "mesh_limit")
        self.assertGreater(failed.issues[0].error, 0.004)
        regions = partition(s, p, chord_tolerance=0.005)
        hole = TrimmedSurface(s, regions, keep=regions.locate(0, 0))
        m = hole.tessellate(chord_tolerance=0.01, bounded=True)
        self.check(m, 0.01)
        self.dense(m, s)
        self.assertTrue(hole.contains(*m.uv.mean(axis=1).T).all())

    def test_sync_withholds_both_at_precision_floor(self):
        a, b = plane(), wall()
        g = intersection_graph(a, b)
        pair = views(a, b, g, (0.2, 0.1), (0.2, 0.6))
        report = synchronize_trims(*pair, bounded=True, chord_tolerance=1e-15)
        self.assertIsNone(report.first)
        self.assertIsNone(report.second)
        (issue,) = report.issues
        self.assertEqual(issue.reason, "bound_precision")
        self.assertEqual(issue.edge, 0)
        self.assertLessEqual(issue.error, 1e-15)
        self.assertGreater(issue.chord_bound, 1e-15)
        with self.assertRaisesRegex(TypeError, "bounded"):
            synchronize_trims(*pair, bounded="false")

    def test_invalid_mode_and_stale_view(self):
        s = cubic()
        f = whole(s)
        for bad in ("false", None, 1, []):
            with self.assertRaisesRegex(TypeError, "bounded"):
                f.tessellate(bounded=bad)
        s.set_weight(0, 2)
        with self.assertRaisesRegex(ValueError, "stale"):
            f.tessellate(bounded=True)
