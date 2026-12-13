"""Analytic normals at native UV corners and after mesh orientation changes."""

import unittest
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from mesh_surf import (
    SplinePanel,
    assemble_shell,
    classify_solid,
    intersection_graph,
    synchronize_trims,
)
from mesh_surf._tessellate import _corner_normals

if __package__:
    from .test_spatial import bowl, plane
    from .test_spline_mesh import cube
    from .test_sync import views, wall
    from .test_tessellation_precision import mixed
    from .test_trim import whole
else:
    from test_spatial import bowl, plane
    from test_spline_mesh import cube
    from test_sync import views, wall
    from test_tessellation_precision import mixed
    from test_trim import whole


def ridge():
    return SplinePanel(
        [[[x, y, z] for y in (0, 1)] for x, z in ((0, 0), (0.5, 1), (1, 0))], degree=1
    )


class CornerNormalTests(unittest.TestCase):
    def test_ridge_selects_the_side_facing_into_the_triangle(self):
        s = ridge()
        view = whole(s)
        original = view.tessellate(bounded=True)
        self.assertIsNone(original.corner_normals)
        m = view.tessellate(bounded=True, normals=np.bool_(True))
        for key in ("vertices", "triangles", "uv", "charts", "error_bounds"):
            assert_array_equal(getattr(m, key), getattr(original, key))
        self.assertEqual(m.corner_normals.shape, (len(m.triangles), 3, 3))
        self.assertFalse(m.corner_normals.flags.writeable)
        on = m.uv[..., 0] == 0.5
        self.assertEqual(len(np.unique(m.corner_normals[on], axis=0)), 2)
        for uv, n in zip(m.uv, m.corner_normals, strict=True):
            side = "-+" if uv[:, 0].mean() < 0.5 else "++"
            assert_allclose(s.normal(*uv.T, side=side), n, atol=1e-13)
        self.assertIsNone(view.tessellate(max_depth=0, normals=True).corner_normals)
        with self.assertRaisesRegex(TypeError, "normals"):
            view.tessellate(normals=1)

    def test_tiny_translated_parameter_triangle_and_partial_batch(self):
        start = 2.0**45
        mid = start + 0.5
        s = SplinePanel(
            [[[x, y, z] for y in (0, 1)] for x, z in ((0, 0), (0.5, 1), (1, 0))],
            degree=1,
            knots=([start, start, mid, start + 1, start + 1], [0, 0, 1, 1]),
        )
        tri = np.array([[mid, 0], [mid, 1], [np.nextafter(mid, start), 0.5]])
        self.assertEqual(tri[:, 0].mean(), mid)
        uv = np.repeat(tri[None], 2051, axis=0)
        normals = _corner_normals(s, np.full(len(uv), -1), uv)
        assert_allclose(normals, s.normal(*uv.transpose(2, 0, 1), side="-+"), atol=1e-13)

    def test_mixed_chart_crease_and_snapshot(self):
        s = mixed(0.0)
        m = whole(s).tessellate(chord_tolerance=0.02, normals=True)
        original = m.corner_normals.copy()
        for chart in np.unique(m.charts):
            rows = m.charts == chart
            uv = m.uv[rows]
            assert_allclose(
                m.corner_normals[rows], s.normal(chart, *uv.transpose(2, 0, 1)), atol=1e-11
            )
        s.set_control_point(0, [0.0, 0.0, 1.0])
        assert_array_equal(m.corner_normals, original)

    def test_sync_and_shell_reversal(self):
        a, b = bowl(-0.04), plane()
        g = intersection_graph(a, b, chord_tolerance=0.005)
        inputs = views(a, b, g, (0.33, 0.67), (0.33, 0.67))
        with self.assertRaisesRegex(TypeError, "normals"):
            synchronize_trims(*inputs, normals="true")
        pair = synchronize_trims(
            *inputs, gap_tolerance=0.0005, chord_tolerance=0.004, bounded=True, normals=True
        )
        self.assertFalse(pair.issues)
        self.assertIs(pair.first.vertices, pair.second.vertices)
        index = pair.seams[0].vertices[0]
        n, m = [f.corner_normals[f.triangles == index][0] for f in (pair.first, pair.second)]
        self.assertGreater(np.linalg.norm(n - m), 0.1)
        shell = assemble_shell(pair)
        self.assertTrue(shell.watertight)
        self.assertFalse(shell.corner_normals.flags.writeable)
        self.assertTrue(shell.flipped.any())
        for i, view in enumerate(pair.views):
            rows = shell.sources == i
            expected = view.surface.normal(*shell.uv[rows].transpose(2, 0, 1))
            expected[shell.flipped[rows]] *= -1
            assert_allclose(shell.corner_normals[rows], expected, atol=1e-13)
        partial = assemble_shell(pair.first, replace(pair.second, corner_normals=None))
        self.assertIsNone(partial.corner_normals)
        with self.assertRaisesRegex(ValueError, "corner normals"):
            assemble_shell(replace(pair.first, corner_normals=np.zeros((1, 3))))

    def test_solid_reverses_inner_boundary_without_changing_shell(self):
        outer = whole(cube()).tessellate(normals=True, chord_tolerance=0.05)
        inner = replace(outer, vertices=0.5 + 0.2 * (outer.vertices - 0.5))
        shell = assemble_shell(outer, inner)
        before = shell.corner_normals.copy()
        solid = classify_solid(shell)
        self.assertTrue(solid.valid, solid.reason)
        self.assertTrue(solid.flipped.any())
        self.assertFalse(solid.corner_normals.flags.writeable)
        expected = before.copy()
        expected[solid.flipped] = -before[solid.flipped, ::-1]
        assert_array_equal(solid.corner_normals, expected)
        assert_array_equal(shell.corner_normals, before)

    def test_undefined_normal_only_blocks_requested_output(self):
        s = SplinePanel([[[x, y, 0] for y in (0, 0, 1)] for x in (0, 1)], degree=(1, 2))
        view = whole(s)
        with self.assertRaisesRegex(ValueError, "undefined"):
            view.tessellate(normals=True, chord_tolerance=0.1)
        b = wall()
        inputs = views(s, b, intersection_graph(s, b), (0.1, 0.1), (0.2, 0.7))
        self.assertFalse(synchronize_trims(*inputs, chord_tolerance=0.1).issues)
        pair = synchronize_trims(*inputs, chord_tolerance=0.1, normals=True)
        self.assertEqual(pair.issues[0].reason, "undefined_normal")
        self.assertIsNone(pair.first)
        self.assertIsNone(pair.second)
