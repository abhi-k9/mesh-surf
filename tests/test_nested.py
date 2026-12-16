"""Checks for repeated local edits on weighted mixed control meshes."""

import unittest

import numpy as np

from mesh_surf import SplineMesh, plan_control_moves


def nested(level=2):
    s = SplineMesh(
        [(0, 0, 0), (1, 0, 0), (1, 1, 0.1), (0, 1, 0), (2, 0, 0.7)],
        [(0, 1, 2, 3), (1, 4, 2)],
        weights=[1, 0.8, 1.3, 0.75, 1],
    )
    for i in range(level):
        h = s.insert_face_point(1)
        s.set_control_point(h, s.control_points[h] + [0, 0, 1e-4 * 16**-i])
    return s


def translation(s, dz=0.001):
    return plan_control_moves(s, {k: [0, 0, dz] for k in s.control_points}, relative=True)


class NestedTests(unittest.TestCase):
    def test_matching_roots(self):
        from mesh_surf._cell_bounds import native_cells
        from mesh_surf._motion import displacement

        s = nested()
        delta = displacement(translation(s))
        a, b = (
            native_cells(q, [4], q._origin, second_order=False, overlay=other)[4][2]
            for q, other in ((s, delta), (delta, s))
        )
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1][0, 0][..., 3], b[1][0, 0][..., 3])
        for i in translation(s).check_motion(allow_poles=True, max_depth=5).issues:
            self.assertEqual((i.bounds.u1, i.bounds.v1), (1, 1))

    def test_nested_rigid_translation(self):
        for depth in (2, 3):
            s = nested(depth)
            move = translation(s)
            report = move.check_motion(
                allow_poles=True, max_depth=9, max_angle=2e-5, min_area_ratio=0.9999
            )
            self.assertTrue(report.clear)
            self.assertLess(report.boxes_checked, 200)
            self.assertFalse(move.check_motion().clear)
            collapse = plan_control_moves(
                s, {i: [0, 0, 0.001] - p for i, p in s.control_points.items()}
            )
            self.assertFalse(collapse.check_motion(allow_poles=True, max_depth=1).clear)
