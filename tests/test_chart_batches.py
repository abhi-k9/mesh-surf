"""Batch and scalar evaluation after local chart refinement."""

import unittest

import numpy as np
from numpy.testing import assert_allclose

from mesh_surf._cell_bounds import native_cells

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


class CorrectionReuseTests(unittest.TestCase):
    def setUp(self):
        self.s, self.h = edited()
        self.detail = self.s._details["chart", 2]
        self.lr = self.detail.lr
        self.uv = np.meshgrid(np.linspace(0.257, 0.749, 31), np.linspace(0.252, 0.745, 29))

    def test_lazy_fields_and_local_invalidation(self):
        s, lr = self.s, self.lr
        s.point(2, *self.uv)
        self.assertTrue(lr._nets)
        for fields in lr._nets.values():
            self.assertEqual(set(fields), {(0, 0)})
        saved = {i: net[0, 0] for i, net in lr._nets.items()}
        s.normal(2, *self.uv)
        orig = s.derivatives(2, *self.uv)
        for i, net in lr._nets.items():
            self.assertIs(net[0, 0], saved[i])
            self.assertEqual(len(net), 6)
            self.assertTrue(all(not x.flags.writeable for x in net.values()))
        s.set_weight(self.h, 1.12)
        affected = set(lr.layout.incident(lr._by_id[self.h]))
        self.assertTrue(affected)
        self.assertGreater(len(lr._nets), 0)
        self.assertEqual(set(lr._nets), set(saved) - affected)
        for i, net in lr._nets.items():
            self.assertIs(net[0, 0], saved[i])
        new = s.derivatives(2, *self.uv)
        self.assertGreater(abs(new.point - orig.point).max(), 1e-4)
        lr._nets.clear()
        assert_allclose(s.derivatives(2, *self.uv), new, atol=1e-13, rtol=0)

    def test_donor_and_handle_edits_reach_bound_queries(self):
        s, lr = self.s, self.lr
        donor = next(iter(self.detail.donors))
        for handle in (self.h, donor):
            for weight in (False, True):
                before = s.derivatives(2, *self.uv)
                if weight:
                    s.set_weight(handle, 1.07 * s.weights[handle])
                else:
                    s.set_control_point(handle, s.control_points[handle] + [0.0, 0.04, 0.01])
                if handle == donor:
                    self.assertFalse(lr._nets)
                groups = native_cells(s, [2], s._origin)[2]
                after = s.derivatives(2, *self.uv)
                self.assertGreater(abs(after.point - before.point).max(), 1e-6)
                lr._nets.clear()
                fresh = native_cells(s, [2], s._origin)[2]
                for (_, a, _), (_, b, _) in zip(groups, fresh, strict=True):
                    for key in a:
                        np.testing.assert_array_equal(a[key], b[key])
                assert_allclose(s.derivatives(2, *self.uv), after, atol=1e-13, rtol=0)

    def test_new_layout_starts_empty_and_noop_keeps_corrections(self):
        s = self.s
        old = s.derivatives(2, *self.uv)
        s.insert_segment(2, "u", 0.53125, 0.375, 0.625, continuity=0)
        self.assertIs(self.detail.lr, self.lr)
        self.assertTrue(self.lr._nets)
        s.insert_segment(2, "v", 0.41)
        self.assertIsNot(self.detail.lr, self.lr)
        self.assertFalse(self.detail.lr._nets)
        assert_allclose(s.derivatives(2, *self.uv), old, atol=2e-11, rtol=1e-11)
