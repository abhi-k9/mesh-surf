"""Tessellation residuals for sub-spacing geometry and rounded vertices."""

import unittest

import numpy as np

from mesh_surf import (
    SplineMesh,
    SplinePanel,
    assemble_shell,
    intersection_graph,
    synchronize_trims,
)
from mesh_surf._tessellate import Constraints, _refine

if __package__:
    from .test_sync import views
    from .test_trim import whole
else:
    from test_sync import views
    from test_trim import whole

OFFSET = 2.0**40
H = np.spacing(OFFSET)


def arch(offset, rise=1, weights=None):
    net = [[[12 * i, y, z] for y in (0, 24)] for i, z in enumerate((0, rise, 0))]
    return SplinePanel(offset + H * np.array(net), degree=(2, 1), weights=weights)


def mixed(offset):
    points = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0.5)])
    s = SplineMesh(points + offset, [(0, 1, 2, 3), (1, 4, 2)], corner_rule="g2")
    handle = s.set_crease(1, 2)
    s.set_control_point(handle, offset + np.array([1, 0.5, 0.125]))
    s.set_weight(handle, 1.25)
    return s


class TessellationPrecisionTests(unittest.TestCase):
    def test_subspacing_arch_and_budgets(self):
        for offset in (0.0, OFFSET, -OFFSET):
            face = whole(arch(offset))
            for opts, reason in (
                ({"max_depth": 0}, "depth_limit"),
                ({"max_triangles": 2}, "triangle_limit"),
            ):
                m = face.tessellate(chord_tolerance=H / 8, **opts)
                self.assertTrue(m.truncated)
                self.assertEqual(m.reason, reason)
                self.assertEqual(len(m.triangles), 2)
                self.assertAlmostEqual(m.max_error / H, 0.5)
                self.assertEqual(m.max_vertex_error, 0)

    def test_stored_midpoint_cannot_be_fixed_by_more_splits(self):
        for offset in (0.0, -OFFSET, OFFSET):
            m = whole(arch(offset)).tessellate(chord_tolerance=H / 8)
            self.assertEqual(len(m.triangles), 6)
            if offset == OFFSET:
                self.assertTrue(m.truncated)
                self.assertEqual(m.reason, "position_precision")
                self.assertEqual(m.max_vertex_error, H / 2)
                self.assertEqual(m.max_error, H / 2)
                self.assertFalse(m.vertices.flags.writeable)
                with self.assertRaisesRegex(ValueError, "truncated"):
                    assemble_shell(m)
            else:
                # At -OFFSET the positive side has twice the resolution.
                self.assertFalse(m.truncated)
                self.assertIsNone(m.reason)
                self.assertAlmostEqual(m.max_error / H, 1 / 8)
                self.assertEqual(m.max_vertex_error, 0)

    def test_vertex_error_included_even_when_within_tolerance(self):
        # The peak rounds up from 1.5 to 2. Its error exceeds all new mid-edge errors.
        m = whole(arch(OFFSET, 3)).tessellate(chord_tolerance=H / 2)
        self.assertFalse(m.truncated)
        self.assertEqual(m.vertices[:, 2].max() - OFFSET, 2 * H)
        self.assertEqual(m.max_error, H / 2)
        self.assertEqual(m.max_vertex_error, H / 2)

    def test_second_split_exposes_rounding(self):
        face = whole(arch(OFFSET, 2))
        good = face.tessellate(chord_tolerance=0.4 * H)
        self.assertFalse(good.truncated)
        self.assertEqual(good.max_vertex_error, 0)
        self.assertAlmostEqual(good.max_error / H, 0.25)
        m = face.tessellate(chord_tolerance=H / 8)
        self.assertEqual(m.reason, "position_precision")
        self.assertEqual(m.max_vertex_error, H / 4)
        self.assertGreater(len(m.vertices), len(good.vertices))

    def test_flat_centroid_need_not_be_representable(self):
        net = [[[x, y, 0] for y in (0, 7)] for x in (0, 5)]
        face = whole(SplinePanel(OFFSET + H * np.array(net), degree=1))
        m = face.tessellate(chord_tolerance=H / 1000, max_depth=0)
        self.assertFalse(m.truncated)
        self.assertLess(m.max_error, H * 1e-13)

    def test_rational_arch(self):
        # Constant weights across v keep y affine. The x coordinate also
        # changes with the rational parameterization, so translate only z.
        for offset in (0, OFFSET):
            face = whole(arch(np.array([0, 0, offset]), weights=[[1, 1], [3, 3], [1, 1]]))
            m = face.tessellate(chord_tolerance=H / 2, max_depth=0)
            # At u=1/3 the rational coordinates are x=168/17, z=12/17.
            self.assertAlmostEqual(m.max_error / H, np.hypot(168 / 17 - 8, 12 / 17))
            self.assertEqual(m.reason, "depth_limit")

    def test_cell_probes_detect_local_edit_between_samples(self):
        points = np.array([(0, 0, 0), (96, 0, 0), (96, 96, 0), (0, 96, 0)])
        s = SplineMesh(OFFSET + H * points, [(0, 1, 2, 3)])
        edit = s.insert_segment(0, "u", 0.39)
        weights = s.basis(0, 0.625, 0.5)
        handle = max(edit.created, key=lambda i: weights.get(i, 0))
        s.set_control_point(handle, s.control_points[handle] + [0, 0, 4 * H])
        m = whole(s).tessellate(chord_tolerance=0.05 * H, max_depth=0)
        self.assertAlmostEqual(m.max_error / H, 2 / 9)
        self.assertEqual(m.reason, "depth_limit")

    def test_mixed_cage_uses_every_incident_chart(self):
        m = whole(mixed(OFFSET)).tessellate(chord_tolerance=0.003)
        self.assertFalse(m.truncated)
        ref = mixed(0)
        errors = []
        self.assertEqual(set(m.charts), set(range(7)))
        for chart in np.unique(m.charts):
            rows = m.charts == chart
            exact = ref.point(int(chart), *m.uv[rows].transpose(2, 0, 1))
            actual = m.vertices[m.triangles[rows]] - OFFSET
            errors.append(np.linalg.norm(exact - actual, axis=-1).max())
        self.assertGreater(max(errors), H / 2)
        self.assertAlmostEqual(m.max_vertex_error, max(errors), places=14)
        self.assertGreaterEqual(m.max_error, m.max_vertex_error)

    def test_protected_rim_and_inserted_center(self):
        uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        state = (np.array([[0, 1, 2]]), uv[None], np.array([-1]), np.array([0]))
        edges = np.array([[0, 1], [1, 2], [2, 0]])
        net = [[[x, y, 0] for y in (0, 16)] for x in (0, 16)]
        plane = SplinePanel(OFFSET + H * np.array(net), degree=1)
        rim = Constraints(edges, dict(enumerate(plane.point(*uv.T))))
        m = _refine(plane, state, H / 10, 4, 100, rim)
        self.assertEqual(m.reason, "position_precision")
        self.assertEqual(len(m.triangles), 3)
        self.assertAlmostEqual(m.max_vertex_error / H, np.sqrt(2) / 3)
        rim.targets[1][2] += H
        m = _refine(plane, state, H / 10, 4, 100, rim)
        self.assertEqual(m.reason, "position_precision")
        self.assertEqual(m.max_vertex_error, H)
        self.assertEqual(len(m.triangles), 1)
        s = arch(OFFSET)
        fixed = Constraints(edges, dict(enumerate(s.point(*uv.T))))
        self.assertEqual(_refine(s, state, H / 10, 4, 100, fixed).reason, "protected_edge")

    def test_sync_with_exact_rim_and_rounded_interior(self):
        for offset in (0, OFFSET):
            dz = np.array([0, 0, offset])
            net = [[[0.5 * i, y, z] for y in (0, 1)] for i, z in enumerate((0, 2 * H, 0))]
            s = SplinePanel(dz + net, degree=(2, 1))
            wall = SplinePanel(
                dz + [[[0.5, y, z] for z in (-8 * H, 8 * H)] for y in (0, 1)], degree=1
            )
            g = intersection_graph(s, wall, tolerance=1e-12, chord_tolerance=H / 8)
            pair = views(s, wall, g, (0.25, 0.5), (0.5, 0.75))
            r = synchronize_trims(*pair, gap_tolerance=H, chord_tolerance=H / 8)
            if offset:
                (issue,) = r.issues
                self.assertEqual(issue.reason, "position_precision")
                self.assertIsNone(issue.edge)
                self.assertAlmostEqual(issue.error / H, 0.25)
                self.assertIsNone(r.first)
                self.assertIsNone(r.second)
            else:
                self.assertFalse(r.issues)
                self.assertIs(r.first.vertices, r.second.vertices)
