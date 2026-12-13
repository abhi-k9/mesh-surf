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
