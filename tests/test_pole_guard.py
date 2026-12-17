"""Length checks around collapsed chart corners."""

import unittest

from mesh_surf import InfluenceField

if __package__:
    from .test_pole import cage, shift
else:
    from test_pole import cage, shift


class Checks(unittest.TestCase):
    def test_rigid(self):
        s = cage()
        m = shift(s)
        opts = {"min_stretch": 0.9999, "max_stretch": 1.0001, "tighten": True}
        self.assertFalse(m.check_motion(**opts).clear)
        r = m.check_motion(**opts, allow_poles=True, keep_regions=True)
        self.assertTrue(r.clear)
        self.assertAlmostEqual(r.stretch_upper, 1, places=6)
        self.assertAlmostEqual(r.stretch_lower, 1, places=6)
        self.assertTrue(r.regions_at(4, 1, 1))

    def test_compact(self):
        if __package__:
            from .test_nested import nested
        else:
            from test_nested import nested
        for level in (1, 2, 5, 8):
            s = nested(level)
            m = InfluenceField(s, [4 + level]).plan_translation([0, 0, 1e-5 * 16.0 ** (1 - level)])
            r = m.check_motion(
                allow_poles=True,
                split_profiles=True,
                min_stretch=0.95,
                max_stretch=1.05,
                max_boxes=48,
            )
            self.assertEqual(r.boxes_checked, 48)
            self.assertTrue(r.clear, (level, r.stretch_lower, r.stretch_upper, len(r.issues)))

    def test_lazy(self):
        from unittest.mock import patch

        m = shift(cage())
        with patch("mesh_surf._pole_stretch.transport", side_effect=AssertionError):
            self.assertTrue(m.check_motion(allow_poles=True, tighten=True).clear)

    def test_aspect_only(self):
        m = shift(cage())
        r = m.check_motion(allow_poles=True, max_anisotropy=1.01)
        self.assertTrue(r.clear)
        self.assertLessEqual(r.anisotropy_upper, 1.01)

    def test_cube(self):
        if __package__:
            from .test_g2 import cube
        else:
            from test_g2 import cube
        s = cube("cubic")
        m = InfluenceField(s, [0]).plan_translation([0.005, 0.004, 0.001])
        r = m.check_motion(allow_poles=True, keep_regions=True, min_stretch=0.95, max_stretch=1.05)
        self.assertTrue(r.clear)
        self.assertEqual(len(s.poles), 8)
        for pole in s.poles:
            for f, u, v in pole.sites:
                a = m.deformation(f, u, v, allow_poles=True)
                for leaf in r.regions_at(f, u, v):
                    self.assertGreaterEqual(a.min_stretch, leaf.stretch_lower)
                    self.assertLessEqual(a.max_stretch, leaf.stretch_upper)

    def test_dormant(self):
        s = cage()
        h = s.insert_face_point(1)
        m = InfluenceField(s, [h]).plan_translation([0, 0, 1e-5])
        opts = {
            "allow_poles": True,
            "split_profiles": True,
            "min_stretch": 0.95,
            "max_stretch": 1.05,
        }
        r = m.check_motion(**opts)
        self.assertTrue(r.clear)
        self.assertEqual(r.boxes_checked, 48)
        m.apply(guard=r)
        self.assertFalse(r.covers(m))

    def test_inversion(self):
        from mesh_surf import RefinementError, plan_control_moves

        s = cage()
        m = plan_control_moves(s, {i: -x for i, x in s.control_points.items()})
        r = m.check_motion(min_stretch=0.9, max_stretch=1.1, allow_poles=True, max_probes=100)
        self.assertFalse(r.clear)
        self.assertLessEqual(r.stretch_lower, 0.01)
        self.assertAlmostEqual(r.witness.fraction, 0.5)
        with self.assertRaises(RefinementError):
            m.apply(guard=r)

    def test_cache(self):
        from mesh_surf import MotionIndex

        s = cage()
        index = MotionIndex(s)
        opts = {"min_stretch": 0.9, "max_stretch": 1.1, "allow_poles": True, "keep_regions": True}
        for h in (1, 4, 0, 1):
            m = InfluenceField(s, [h]).plan_translation([0.005, 0.004, 0.001])
            r = m.check_motion(**opts, motion_index=index)
            self.assertEqual(r, m.check_motion(**opts))
            self.assertTrue(r.clear)

    def test_skipped(self):
        s = cage()
        h = s.insert_face_point(1)
        m = InfluenceField(s, [h]).plan_translation([0, 0, 1e-5])
        r = m.check_motion(allow_poles=True, split_profiles=True, max_boxes=3, max_stretch=1.05)
        self.assertTrue(r.budget_exhausted)
        self.assertFalse(r.clear)
        self.assertGreater(r.profile_windows_skipped, 0)
