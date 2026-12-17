"""Selection drag thresholds."""

import unittest

import numpy as np

from mesh_surf import InfluenceField

if __package__:
    from .test_drag_index import grid
else:
    from test_drag_index import grid


class Checks(unittest.TestCase):
    @staticmethod
    def plane():
        return InfluenceField(grid(2), [2, 3]).translation_sites(0.5, 0.5)

    def test_projection(self):
        ds = np.array([[-1, 0, 2], [-2, 0, 1], [1, 0, -1], [0, 0, 0]])
        p = self.plane()
        np.testing.assert_allclose(p.projected_limit(ds, min_area_ratio=0.25), [0.75, 0.375, 1, 1])
        self.assertAlmostEqual(p.projected_limit(ds[1]), 0.5)

    def test_angular(self):
        p = self.plane()
        self.assertAlmostEqual(p.angle_limit([-1, 0, 2], max_angle=np.pi / 4), 1 / 3)
        self.assertEqual(p.angle_limit([-2, 0, 0]), 0.5)
        self.assertEqual(p.angle_limit([-2, 0, 0], max_angle=0), 0.5)
        self.assertEqual(p.angle_limit([0, 0, 1], max_angle=0), 0)

    def test_growth(self):
        p = self.plane()
        ds = [[0, 0, 1], [1, 0, 0], [-3, 0, 0], [0, 0, 0]]
        np.testing.assert_allclose(p.growth_limit(ds, max_area_ratio=1), [0, 0, 2 / 3, 1])
        np.testing.assert_allclose(p.growth_limit(ds, max_area_ratio=1.25), [0.75, 0.25, 0.75, 1])
        cap = np.nextafter(1.0, 2.0)
        self.assertAlmostEqual(p.growth_limit(ds[1], max_area_ratio=cap) / (cap - 1), 1)

    def test_combined(self):
        ds = [[-1, 0, 0], [0, 0, 3], [1, 0, 0], [0, 1, 0]]
        lim = self.plane().limits(ds, min_area_ratio=0.2, max_angle=np.pi / 4, max_area_ratio=1.5)
        np.testing.assert_array_equal(lim.reason, ["area", "angle", "growth", "full"])
        np.testing.assert_allclose(lim.fraction, [0.8, 1 / 3, 0.5, 1])

    def test_reduce(self):
        f = InfluenceField(grid(), [7])
        ds = np.ones((3, 2, 3))
        for sites in (
            f.translation_sites([[0.11], [0.35]], [0.13, 0.17]),
            f.translation_sites([], []),
            self.plane(),
        ):
            result = sites.limiting_fraction(ds, max_angle=0.15)
            self.assertEqual(result.shape, (3, 2))
            self.assertEqual(
                result[0, 0], np.min(sites.limits(ds[0, 0], max_angle=0.15).fraction, initial=1.0)
            )

    def test_hint(self):
        m = InfluenceField(grid(2), [2, 3]).plan_translation([1, 0, 0])
        r = m.limit_motion(steps=1, initial_fraction=0.34, max_area_ratio=1.35)
        self.assertAlmostEqual(r.fraction, 0.34)
        self.assertTrue(r.check.covers(r.move))
        self.assertEqual(r.trials, 2)
        for t in (-0.1, 1.2, np.nan):
            with self.assertRaises(ValueError):
                m.limit_motion(initial_fraction=t)

    def test_seeded(self):
        p = self.plane()
        r = p.limit_motion([1, 0, 0], max_area_ratio=1.2, steps=1)
        self.assertGreater(r.fraction, 0.19)
        self.assertLess(r.fraction, 0.2)
        self.assertTrue(r.check.covers(r.move))
        self.assertTrue(r.check.clear)
        self.assertEqual(r.trials, 2)
        r.apply()
        self.assertTrue(p.stale)

    def test_blind(self):
        p = InfluenceField(grid(), [7]).translation_sites(0.95, 0.95)
        d = [0, 0, 2]
        self.assertEqual(p.limiting_fraction(d, max_angle=0.1), 1.0)
        r = p.limit_motion(d, max_angle=0.1, total_boxes=4, steps=8)
        self.assertTrue(r.budget_exhausted)
        self.assertEqual(r.fraction, 0)
        self.assertTrue(r.check.covers(r.move))
        self.assertEqual(r.move.motions, ())

    def test_random(self):
        p = self.plane()
        d = np.random.default_rng(19).normal(size=(120, 3))
        limits = {"min_area_ratio": 0.35, "max_area_ratio": 1.3, "max_angle": 0.45}
        lim = p.limits(d, **limits)

        def allowed(t):
            r = p.response(t[:, None] * d)
            return (r.projected_area_ratio > 0.35) & (r.area_ratio <= 1.3) & (r.angle <= 0.45)

        self.assertTrue(allowed(lim.fraction * 0.9999999).all())
        self.assertFalse(allowed(lim.fraction * 1.0000001)[lim.fraction < 1].any())
