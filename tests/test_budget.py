"""Adaptive allocation between a finer mesh and narrower integration bounds."""

import unittest

from mesh_surf import tessellate_to_properties

if __package__:
    from .test_area import cylinder, whole
else:
    from test_area import cylinder, whole


def fit(**kwargs):
    options = {
        "chord_tolerance": 1.0,
        "mass_tolerance": 0.01,
        "normal_tolerance": 0.35,
        "bound_normals": True,
        "bounded": True,
        "max_elements": 3500,
    }
    return tessellate_to_properties(whole(cylinder()), **{**options, **kwargs})


class BudgetTests(unittest.TestCase):
    def test_close_call(self):
        self.assertFalse(fit().converged)
        r = fit(strategy="adaptive")
        self.assertTrue(r.converged)
        self.assertLessEqual(r.elements_checked, 3500)
        self.assertEqual(r.history[0].check.reason, "deferred")
        self.assertFalse(r.history[0].check.decided)
        self.assertTrue(r.check.passed)
        self.assertLessEqual(r.check.errors.mass[1], 0.01)

    def test_no_deferral_on_last_pass(self):
        r = fit(strategy="adaptive", max_passes=1)
        self.assertFalse(r.converged)
        self.assertEqual(r.reason, "integration_element_limit")
        with self.assertRaisesRegex(ValueError, "strategy"):
            fit(strategy="bad")

    def test_skip_satisfied_chords(self):
        r = fit(strategy="adaptive", max_passes=2)
        self.assertTrue(r.converged)
        self.assertEqual(r.passes, 2)
        self.assertGreater(r.history[1].triangles, r.history[0].triangles)
        self.assertEqual(r.history[1].new_evaluations, 0)
        self.assertLessEqual(r.mesh.error_bound, r.chord_tolerance)
        self.assertLessEqual(r.mesh.normal_bound, 0.35)

    def test_resolve_prior_sheet_on_failed_speculation(self):
        r = fit(strategy="adaptive", mass_tolerance=0.012, max_triangles=32, max_elements=15000)
        self.assertTrue(r.converged)
        self.assertTrue(r.check.passed)
        self.assertEqual(r.history[0].check.reason, "deferred")
        self.assertEqual(r.history[-1].fallback_reason, "mesh_triangle_limit")
        self.assertFalse(r.mesh.truncated)
        self.assertEqual(len(r.mesh.triangles), 32)
        self.assertLessEqual(r.elements_checked, 15000)
        self.assertEqual(r.elements_checked, sum(x.new_evaluations for x in r.history))

    def test_fixed_integration_can_still_qualify_a_finer_mesh(self):
        r = fit(strategy="adaptive", max_elements=1500)
        self.assertTrue(r.converged)
        self.assertEqual(r.history[0].check.reason, "deferred")
        self.assertEqual(r.history[1].new_evaluations, 0)
        self.assertLessEqual(r.elements_checked, 1500)
        impossible = fit(strategy="adaptive", max_elements=2)
        self.assertFalse(impossible.converged)
        self.assertEqual(impossible.reason, "integration_element_limit")
        self.assertEqual(impossible.passes, 1)
