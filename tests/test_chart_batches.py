"""Batch and scalar evaluation after local chart refinement."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

if __package__:
    from .test_spline_mesh import mixed
else:
    from test_spline_mesh import mixed


def edited():
    s = mixed(corner_rule="g2")
    s.set_crease(1, 2)
    keys = s.insert_segment(2, "u", 0.53125, 0.375, 0.625, continuity=0).created
    basis = s.basis(2, 0.53125, 0.5)
    h = max(keys, key=lambda k: basis.get(k, 0))
    s.set_weight(h, 1.5)
    s.set_control_point(h, s.control_points[h] + [0, 0, 0.15])
    return s, h


class ChartBatchTests(unittest.TestCase):
    def test_broadcast_and_one_sided_knots(self):
        s, _ = edited()
        u, v = np.meshgrid([0.75, 0.53125, 0.42, 0.25, 0.53125], [0.49, 0.18, 0.625, 0.54])
        for side in ("++", "+-", "-+", "--"):
            jet = s.derivatives(2, u, v, side=side)
            normal = s.normal(2, u, v, side=side)
            for idx in np.ndindex(u.shape):
                args = (2, u[idx], v[idx])
                expected = s.derivatives(*args, side=side)
                assert_allclose([arr[idx] for arr in jet], expected, rtol=1e-12, atol=1e-12)
                assert_allclose(normal[idx], s.normal(*args, side=side), atol=1e-12)
                weights = s.basis(*args, side=side)
                controls = s.control_points
                assert_allclose(
                    jet.point[idx], sum(w * controls[i] for i, w in weights.items()), atol=1e-12
                )
        self.assertGreater(
            np.linalg.norm(
                s.derivatives(2, 0.53125, 0.5).du - s.derivatives(2, 0.53125, 0.5, side="-+").du
            ),
            0.01,
        )

    def test_chunk_boundaries_and_noncontiguous_samples(self):
        s, _ = edited()
        # Keep every sample in one half-cell to force two full blocks.
        uv = np.random.default_rng(496).uniform(0.26, 0.49, (2, 16391))[:, ::-1]
        sites = [0, 8191, 8192, 16383, 16384, -1]
        for method in (s.point, s.normal, s.derivatives):
            vals = np.asarray(method(2, *uv))
            assert_allclose(vals[..., sites, :], method(2, *uv[:, sites]), atol=1e-12, rtol=1e-12)
        self.assertEqual(s.point(2, [], 0.5).shape, (0, 3))
