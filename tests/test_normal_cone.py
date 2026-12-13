"""Native normal variation on rational panels and connected spline charts."""

import unittest

import numpy as np

from mesh_surf import SplinePanel, normal_cone, normal_cones

if __package__:
    from .test_chart_batches import edited
    from .test_creases import ridge
    from .test_panel import cylinder
    from .test_spatial import sheet
    from .test_spline_mesh import cube
    from .test_trim import whole
else:
    from test_chart_batches import edited
    from test_creases import ridge
    from test_panel import cylinder
    from test_spatial import sheet
    from test_spline_mesh import cube
    from test_trim import whole


class ConeTests(unittest.TestCase):
    def test_crease_limits_and_native_direction(self):
        s = ridge()
        left = normal_cone(s, (0, 0.37, 0, 1))
        right = normal_cone(s, (0.37, 1, 0, 1))
        self.assertTrue(left.regular and right.regular)
        self.assertLess(max(left.half_angle, right.half_angle), 1e-10)
        both = normal_cone(s, direction=(0, 0, 10))
        self.assertAlmostEqual(both.half_angle, np.arctan(1 / 0.37), places=11)
        self.assertEqual(both.axis, (0.0, 0.0, 1.0))

    def test_mesh_and_bad_windows(self):
        s = sheet()
        self.assertLess(normal_cone(s, chart=0).half_angle, 1e-10)
        with self.assertRaisesRegex(ValueError, "chart"):
            normal_cone(s)
        for bounds in ([0, 0, 0, 1], [-1, 1, 0, 1], [1, 2], [0, 1, 0, np.nan]):
            with self.assertRaisesRegex(ValueError, "bounds"):
                normal_cone(s, bounds, chart=0)

    def test_cylinder_converges_with_controlled_work(self):
        s = cylinder()
        stop = normal_cone(s, max_depth=8, target_angle=0.9)
        self.assertTrue(stop.regular)
        self.assertLessEqual(stop.half_angle, 0.9)
        self.assertGreaterEqual(stop.half_angle, np.pi / 4)
        self.assertEqual(stop.boxes_checked, 5)
        limited = normal_cone(s, max_depth=8, max_boxes=6)
        self.assertTrue(limited.budget_exhausted)
        self.assertEqual(limited.half_angle, stop.half_angle)
        deep = normal_cone(s, max_depth=3)
        self.assertLessEqual(deep.half_angle, stop.half_angle)
        self.assertGreaterEqual(deep.half_angle, np.pi / 4)
        for key, value in (("max_boxes", 0), ("max_depth", -1), ("target_angle", 4)):
            with self.assertRaisesRegex(ValueError, key):
                normal_cone(s, **{key: value})

    def test_batch_window_order_and_final_block(self):
        s = cylinder()
        starts = np.linspace(0, 0.9, 519)
        boxes = np.column_stack((starts, starts + 0.1, starts * 0, starts * 0 + 1))
        for axis in (None, (2, 2, 0)):
            cones = normal_cones(s, boxes, direction=axis)
            self.assertEqual(len(cones), len(boxes))
            for i in (0, 250, 511, 512, 518):
                ref = normal_cone(s, boxes[i], direction=axis)
                self.assertEqual(cones[i].bounds, ref.bounds)
                self.assertAlmostEqual(cones[i].half_angle, ref.half_angle)
        self.assertEqual(normal_cones(s, np.empty((0, 4))), ())
        with self.assertRaisesRegex(ValueError, "windows"):
            normal_cones(s, [[-1, 1, 0, 1]])

    def test_obtuse_incidence_is_not_a_full_sphere(self):
        cone = normal_cone(sheet(), chart=0, direction=(1, 0, -1))
        self.assertAlmostEqual(cone.half_angle, 3 * np.pi / 4, places=11)
        self.assertEqual(normal_cone(sheet(), chart=0, direction=(0, 0, -1)).half_angle, np.pi)
        s = cylinder()
        angles = normal_cones(s, [[0, 0.1, 0, 1], [0.8, 1, 0, 1]], direction=(-0.5, -0.3, 1.0))
        for c in angles:
            u = np.linspace(*c.bounds[:2], 501)
            actual = np.arccos(s.normal(u, 0.5) @ c.axis)
            self.assertLessEqual(actual.max(), c.half_angle)

    def test_oblique_weighted_plane_and_mixed_detail(self):
        s = SplinePanel(
            [[[i, j, i + 2 * j] for j in (0, 1)] for i in (0, 1)],
            degree=1,
            weights=[[1, 1], [1.2, 1.2]],
        )
        self.assertLess(normal_cone(s).half_angle, 1e-9)
        mesh, _ = edited()
        c = normal_cone(mesh, (0.51, 0.55, 0.45, 0.55), chart=2, max_depth=2)
        u, v = np.meshgrid(np.linspace(0.51, 0.55, 15), np.linspace(0.45, 0.55, 15))
        for side in ("++", "-+"):
            angle = np.arccos(np.clip(mesh.normal(2, u, v, side=side) @ c.axis, -1, 1))
            self.assertLessEqual(angle.max(), c.half_angle)

    def test_zero_rank_chart_corner_stops_unproductive_refinement(self):
        s = cube()
        m = whole(s).tessellate(normal_tolerance=2.0, bound_normals=True, chord_tolerance=1.0)
        self.assertEqual(m.reason, "singular_parameter")
        self.assertEqual(len(m.triangles), 12)
        self.assertTrue(np.isinf(m.normal_bound))
        corners = normal_cones(s, [[0, 0.2, 0.8, 1], [0.8, 1, 0, 0.2]], chart=0)
        self.assertTrue(all(not c.regular for c in corners))
        c = normal_cone(s, chart=0, max_depth=8)
        self.assertEqual(c.boxes_checked, 1)
        self.assertFalse(c.regular)
        self.assertTrue(normal_cone(cube(corner_rule="g2"), chart=0, max_depth=2).regular)
