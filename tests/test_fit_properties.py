"""Physical tolerance comparisons during trim meshing."""

import unittest

from mesh_surf import tessellate_to_properties

if __package__:
    from .test_area import cylinder, plane, whole
else:
    from test_area import cylinder, plane, whole


class PropertyMeshTests(unittest.TestCase):
    def test_sheet(self):
        result = tessellate_to_properties(
            whole(plane()),
            mass_tolerance=1e-8,
            centroid_tolerance=1e-8,
            inertia_tolerance=1e-8,
            bounded=True,
        )
        self.assertTrue(result.converged)
        self.assertEqual(result.passes, 1)
        self.assertTrue(result.check.passed)
        self.assertLessEqual(result.mesh.error_bound, 0.001)

    def test_curve(self):
        result = tessellate_to_properties(
            whole(cylinder()), chord_tolerance=1.0, mass_tolerance=0.05
        )
        self.assertTrue(result.converged)
        self.assertGreater(result.passes, 1)
        self.assertGreater(len(result.mesh.triangles), 2)
        self.assertLessEqual(result.check.errors.mass[1], 0.05)

    def test_limits(self):
        trim = whole(cylinder())
        for opts, reason in (
            ({"max_passes": 1}, "pass_limit"),
            ({"max_elements": 2}, "integration_element_limit"),
            ({"mesh_depth": 0, "chord_tolerance": 0.001}, "mesh_depth_limit"),
        ):
            r = tessellate_to_properties(
                trim, mass_tolerance=0.05, **{"chord_tolerance": 1.0, **opts}
            )
            self.assertFalse(r.converged)
            self.assertEqual(r.reason, reason)
        with self.assertRaisesRegex(ValueError, "tolerance"):
            tessellate_to_properties(trim)
        with self.assertRaisesRegex(TypeError, "TrimmedSurface"):
            tessellate_to_properties(plane(), mass_tolerance=0.05)

    def test_reuse_trim_boundary(self):
        from unittest.mock import patch

        trim = whole(cylinder())
        with patch.object(trim, "tessellate", wraps=trim.tessellate) as build:
            r = tessellate_to_properties(
                trim, chord_tolerance=0.5, mass_tolerance=0.03, bounded=True
            )
        self.assertEqual(build.call_count, 1)
        self.assertGreater(r.passes, 1)
        self.assertTrue(r.converged)
        self.assertLessEqual(r.mesh.error_bound, r.chord_tolerance)

    def test_later_mesh_limit(self):
        r = tessellate_to_properties(
            whole(cylinder()), chord_tolerance=1.0, mass_tolerance=0.03, max_triangles=2
        )
        self.assertEqual(r.reason, "mesh_triangle_limit")
        self.assertTrue(r.mesh.truncated)
        self.assertIsNone(r.check)

    def test_angular_limits(self):
        trim = whole(cylinder())
        r = tessellate_to_properties(
            trim, chord_tolerance=1.0, mass_tolerance=0.05, normal_tolerance=0.3, bound_normals=True
        )
        self.assertTrue(r.converged)
        self.assertLessEqual(r.mesh.normal_bound, 0.3)
        self.assertIsNotNone(r.mesh.corner_normals)
        with self.assertRaisesRegex(ValueError, "normal_tolerance"):
            tessellate_to_properties(trim, mass_tolerance=0.05, bound_normals=True)

    def test_normals_survive_later_passes(self):
        r = tessellate_to_properties(
            whole(cylinder()), chord_tolerance=1.0, mass_tolerance=0.05, normals=True
        )
        self.assertGreater(r.passes, 1)
        self.assertEqual(r.mesh.corner_normals.shape, (len(r.mesh.triangles), 3, 3))

    def test_per_candidate_work(self):
        r = tessellate_to_properties(
            whole(cylinder()),
            chord_tolerance=1.0,
            mass_tolerance=0.02,
            centroid_tolerance=0.02,
            inertia_tolerance=0.02,
        )
        self.assertEqual(len(r.history), r.passes)
        self.assertEqual(sum(p.new_evaluations for p in r.history), r.elements_checked)
        self.assertEqual(r.history[-1].triangles, len(r.mesh.triangles))
        self.assertEqual(r.history[-1].check, r.check)
        self.assertTrue(r.check.passed)
        self.assertTrue(all(p.check.exceeded for p in r.history[:-1]))

    def test_trace_includes_unfinished_mesh(self):
        r = tessellate_to_properties(
            whole(cylinder()), chord_tolerance=1.0, mass_tolerance=0.02, max_triangles=2
        )
        self.assertIsNone(r.history[-1].check)
        self.assertEqual(r.history[-1].new_evaluations, 0)
        self.assertEqual(r.passes, len(r.history))
