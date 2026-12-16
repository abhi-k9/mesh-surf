"""Mixed derivative constraints and reusable CAD editing operations."""

import unittest

import numpy as np

from mesh_surf import JetConstraint, JetEditor, RefinementError

if __package__:
    from .test_move import panel
    from .test_spline_mesh import mixed
else:
    from test_move import panel
    from test_spline_mesh import mixed


class JetEditorTests(unittest.TestCase):
    def test_prescribe_complete_jet(self):
        for s, site in ((panel(), (0.5, 0.5)), (mixed(), (4, 0.5, 0.5))):
            if len(site) == 3:
                s.insert_segment(4, "u", 0.47)
            initial = s.derivatives(*site)
            editor = JetEditor(s, [JetConstraint(site, k) for k in initial._fields])
            self.assertEqual(editor.rank, 6)
            target = np.array(initial)
            target[1, 2] += 0.02
            target[4, 1] -= 0.03
            move = editor.plan(target)
            move.apply()
            np.testing.assert_allclose(s.derivatives(*site), target, atol=1e-11)
            with self.assertRaisesRegex(ValueError, "stale"):
                editor.plan(target)

    def test_incompatible_tangents(self):
        c = JetConstraint((0.4, 0.4), "du")
        with self.assertRaisesRegex(RefinementError, "incompatible"):
            JetEditor(panel(), [c, c]).plan([[1, 0, 0], [0, 1, 0]], relative=True)
        with self.assertRaisesRegex(ValueError, "component"):
            JetConstraint((0, 0), "dx")

    def test_component_budgets(self):
        s = panel()
        site = (0.47, 0.32)
        editor = JetEditor(s, [JetConstraint(site, k) for k in ("point", "du", "duv")])
        p = editor.plan([[0.01, 0, 0], [0, 0, 0], [0, 0, 0]], relative=True)
        self.assertEqual(max(p.residuals), p.residual)
        self.assertEqual(len(p.residuals), 3)
        self.assertGreater(p.residual, 0)
        with self.assertRaisesRegex(ValueError, "constraint"):
            p.apply(max_residual=[1, 2])
        with self.assertRaisesRegex(RefinementError, "constraint"):
            p.apply(max_residual=[0, 0, 0])
        self.assertFalse(p.stale)
        p.apply(max_residual=[1e-12, 1e-10, 1e-8])
