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
