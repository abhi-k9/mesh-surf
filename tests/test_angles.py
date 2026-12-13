"""Angular quality of oriented trim triangles."""

import unittest
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose

from mesh_surf import assemble_shell, classify_solid

if __package__:
    from .test_creases import ridge
    from .test_shell import box
    from .test_spatial import bowl
    from .test_trim import whole
else:
    from test_creases import ridge
    from test_shell import box
    from test_spatial import bowl
    from test_trim import whole


class AngleTests(unittest.TestCase):
    def test_off_center_ridge_and_position_only_pass(self):
        view = whole(ridge())
        self.assertIsNone(view.tessellate(chord_tolerance=1).max_corner_angle)
        coarse = view.tessellate(chord_tolerance=0.01, bounded=True, normals=True)
        self.assertGreater(coarse.max_corner_angle, 1)
        self.assertFalse(coarse.corner_angles.flags.writeable)
        aligned = view.tessellate(conform_creases=True, normals=True)
        self.assertLess(aligned.max_corner_angle, 1e-13)

    def test_orientation_storage_scale_and_small_angles(self):
        m = whole(bowl(0)).tessellate(chord_tolerance=0.2, normals=True)
        a, b, c = m.vertices[m.triangles].transpose(1, 0, 2)
        f = np.cross(b - a, c - a)
        f /= np.linalg.norm(f, axis=1, keepdims=True)
        expected = np.arccos(np.sum(m.corner_normals * f[:, None], axis=2))
        for scale in (1e-175, 1.0, 1e175):
            assert_allclose(
                replace(m, vertices=m.vertices * scale).corner_angles, expected, atol=1e-14
            )
        self.assertTrue(np.isinf(replace(m, vertices=m.vertices * 0).max_corner_angle))
        meshes, joins = box()
        tagged = []
        for part in meshes:
            a, b, c = part.vertices[part.triangles].transpose(1, 0, 2)
            normals = np.cross(b - a, c - a)
            tagged.append(replace(part, corner_normals=np.repeat(normals[:, None], 3, axis=1)))
        shell = assemble_shell(*tagged, joins=joins)
        self.assertTrue(shell.flipped.any())
        self.assertEqual(shell.max_corner_angle, 0.0)
        self.assertEqual(classify_solid(shell).max_corner_angle, 0.0)
        flat = tagged[0]
        tiny = flat.corner_normals.copy()
        tiny[..., 0] = 1e-14
        self.assertEqual(replace(flat, corner_normals=tiny).max_corner_angle, 1e-14)
        self.assertEqual(replace(flat, corner_normals=-flat.corner_normals).max_corner_angle, np.pi)
