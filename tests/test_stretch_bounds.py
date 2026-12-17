"""Regional length ratios."""

import unittest

import numpy as np

from mesh_surf import plan_control_moves

if __package__:
    from .test_drag_index import grid
else:
    from test_drag_index import grid


class Checks(unittest.TestCase):
    @staticmethod
    def box(x):
        from mesh_surf._bounds import Bounds

        a = np.array([x], dtype=float)
        return Bounds(a, a)

    def test_metric(self):
        from mesh_surf._strain_bounds import _eigenvalues

        a, b = _eigenvalues(
            tuple(map(self.box, [4, 0, 0.25, 1])), tuple(map(self.box, [1, 0, -0.125]))
        )
        self.assertAlmostEqual(a[0], -0.5)
        self.assertAlmostEqual(b[0], 0.25)

    def test_shear(self):
        from mesh_surf._strain_bounds import _eigenvalues

        a, b = _eigenvalues(tuple(map(self.box, [1, 0, 1, 1])), tuple(map(self.box, [0, 1, 1])))
        self.assertAlmostEqual(b[0], (1 + np.sqrt(5)) / 2)
        self.assertAlmostEqual(a[0], (1 - np.sqrt(5)) / 2)

    def test_interior(self):
        from mesh_surf._strain_bounds import stretches

        a, b = stretches(*map(self.box, [[1, 0, 0], [0, 1, 0], [-1, 1, 0], [-1, -1, 0]]))
        self.assertAlmostEqual(a[0], np.sqrt(0.5))
        self.assertAlmostEqual(b[0], 1)

    def test_expansion(self):
        from mesh_surf._strain_bounds import stretches

        a, b = stretches(*map(self.box, [[1, 0, 0], [0, 1, 0], [4, 0, 0], [0, 0.1, 0]]))
        self.assertAlmostEqual(a[0], 1)
        self.assertAlmostEqual(b[0], 5)

    def test_svd(self):
        from mesh_surf._bounds import Bounds
        from mesh_surf._strain_bounds import stretches

        rng = np.random.default_rng(92)
        x = rng.normal(size=(4, 128, 3))
        u, v, a, b = x
        lo, hi = stretches(*(Bounds(z, z) for z in x))
        U = np.stack((u, v), axis=-1)
        A = np.stack((a, b), axis=-1)
        dual = np.linalg.pinv(U)
        for t in np.linspace(0, 1, 51):
            s = np.linalg.svd((U + t * A) @ dual, compute_uv=False)
            self.assertTrue(np.all(lo <= s[:, 1] + 1e-13))
            self.assertTrue(np.all(s[:, 0] <= hi + 1e-13))

    def test_guard(self):
        s = grid(2)
        m = plan_control_moves(s, {i: p * [2, 0.5, 1] for i, p in s.control_points.items()})
        r = m.check_motion(min_stretch=0.49, max_stretch=2.01, keep_regions=True)
        self.assertTrue(r.clear)
        self.assertAlmostEqual(r.stretch_lower, 0.5)
        self.assertAlmostEqual(r.stretch_upper, 2)
        self.assertEqual(r.stretch_lower, r.regions[0].stretch_lower)
        self.assertFalse(m.check_motion(min_stretch=0.51).clear)
        self.assertFalse(m.check_motion(max_stretch=1.99).clear)
        self.assertTrue(m.check_motion().clear)

    def test_product(self):
        s = grid(2)
        m = plan_control_moves(s, {i: [p[0] + p[1], p[1], 0] for i, p in s.control_points.items()})
        r = m.check_motion(min_stretch=0.61, max_stretch=1.62)
        self.assertTrue(r.clear)
        self.assertAlmostEqual(r.stretch_lower, (np.sqrt(5) - 1) / 2)

    def test_witness(self):
        s = grid(2)
        m = plan_control_moves(s, {i: [-p[1], p[0], 0] for i, p in s.control_points.items()})
        w = m.check_motion(min_stretch=0.8, max_probes=1).witness
        self.assertEqual(w.reason, "compression")
        self.assertEqual(w.fraction, 0.5)
        self.assertAlmostEqual(w.value, np.sqrt(0.5))

    def test_search(self):
        from mesh_surf import InfluenceField

        m = InfluenceField(grid(2), [2, 3]).plan_translation([1, 0, 0])
        opts = {"max_stretch": 1.25, "max_probes": 1}
        self.assertEqual(m.check_motion(**opts).witness.reason, "stretch")
        r = m.limit_motion(**opts)
        p = m.limit_collisions(affected_only=True, motion_limits=opts)
        self.assertEqual(r.fraction, p.fraction)
        self.assertLessEqual(r.fraction, 0.25)
        self.assertGreater(r.fraction, 0.24)
        for opts in ({"min_stretch": 1.1}, {"max_stretch": 0.98}, {"max_stretch": np.inf}):
            with self.assertRaises(ValueError):
                m.scaled(0).check_motion(**opts)
        p.apply()

    def test_unknown(self):
        from mesh_surf import InfluenceField

        m = InfluenceField(grid(), [7]).plan_translation([0.1, 0, 0])
        self.assertTrue(np.isinf(m.check_motion().stretch_upper))
        r = m.check_motion(max_boxes=1, max_stretch=1.2)
        self.assertTrue(r.budget_exhausted)
        self.assertFalse(r.clear)
        self.assertEqual(m.scaled(0).check_motion(max_stretch=1.0).stretch_lower, 1)

    def test_parallel(self):
        from mesh_surf._bounds import Bounds
        from mesh_surf._strain_bounds import stretches

        rng = np.random.default_rng(1027)
        for width in (1.0e-2, 1.0e-4, 1.0e-7, 1.0e-9):
            u = rng.normal(size=(512, 3))
            v = u + width * rng.normal(size=u.shape)
            matrix = 0.03 * rng.normal(size=(len(u), 3, 3))
            a, b = (np.einsum("...ij,...j->...i", matrix, x) for x in (u, v))
            with np.errstate(all="ignore"):
                lo, hi = stretches(*(Bounds(x, x) for x in (u, v, a, b)))
            U = np.stack((u, v), axis=-1)
            A = np.stack((a, b), axis=-1)
            values = np.linalg.svd((U + A) @ np.linalg.pinv(U), compute_uv=False)
            self.assertTrue(np.all(lo <= values[:, 1] + 1e-11))
            self.assertTrue(np.all(hi >= values[:, 0] - 1e-11))
            self.assertTrue(np.isfinite(hi).any())

    def test_isotropic(self):
        from mesh_surf._strain_bounds import stretches

        for eps in (0, 1.0e-8, 1.0e-3):
            lo, hi = stretches(
                *map(self.box, [[1, 0, 0], [1, 0.01, 0], [0.3, 0, 0], [0.3, 0.003 + eps, 0]])
            )
            self.assertGreaterEqual(hi[0], 1.3 + 100 * eps)
            self.assertLessEqual(lo[0], 1.0)

    def test_area_under_shear(self):
        from mesh_surf._motion_interval import swept

        for width in (1.0e-3, 1.0e-5, 1.0e-8):
            u, v = np.array([1.0, 2, 0]), np.array([1.0, 2, width])
            a, b = u * [0.2, 0.2, 0], v * [0.2, 0.2, -0.1]
            low, angle, high = swept(*map(self.box, (u, v, a, b)), expansion=True)
            self.assertLessEqual(low[0], 1)
            self.assertGreaterEqual(high[0], 1.08)
            self.assertLess(high[0], 1.081)
            self.assertLess(angle[0], 0.001)

    def test_anisotropy(self):
        s = grid(3)
        m = plan_control_moves(
            s, {i: [(0, 0.5, 2.5)[int(x)], y, z] for i, (x, y, z) in s.control_points.items()}
        )
        r = m.check_motion(max_anisotropy=2.01, keep_regions=True)
        self.assertTrue(r.clear)
        self.assertAlmostEqual(r.anisotropy_upper, 2)
        self.assertAlmostEqual(r.stretch_upper / r.stretch_lower, 4)
        self.assertEqual(r.anisotropy_upper, max(x.anisotropy_upper for x in r.regions))

    def test_anisotropy_witness(self):
        s = grid(2)
        m = plan_control_moves(s, {i: p * [2, 0.5, 1] for i, p in s.control_points.items()})
        r = m.check_motion(max_anisotropy=3.0, max_probes=1)
        self.assertFalse(r.clear)
        w = r.witness
        self.assertEqual(w.reason, "anisotropy")
        self.assertAlmostEqual(w.value, m.deformation(*w.uv, fraction=w.fraction).anisotropy)
        trial = m.limit_motion(max_anisotropy=3.0, steps=6)
        self.assertGreater(trial.fraction, 0.75)
        self.assertLessEqual(trial.fraction, 0.8)
        self.assertTrue(trial.check.covers(trial.move))

    def test_anisotropy_budget(self):
        from mesh_surf import InfluenceField

        m = InfluenceField(grid(), [7]).plan_translation([0, 0, 0.02])
        r = m.check_motion(max_anisotropy=2.0, max_boxes=1)
        self.assertFalse(r.clear)
        self.assertTrue(np.isinf(r.anisotropy_upper))
        self.assertEqual(m.scaled(0).check_motion(max_anisotropy=1).anisotropy_upper, 1)
        for x in (0.99, np.inf, 1j, np.nan):
            with self.assertRaises(ValueError):
                m.check_motion(max_anisotropy=x)
