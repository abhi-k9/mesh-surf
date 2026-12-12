"""Numerical checks for the LR basis, transfer, and displacement estimates."""

import numpy as np

from mesh_surf import SplinePanel
from mesh_surf._lr import extraction


def check_transfer():
    """Test four refinement maps on identity coefficients, independently of 3D data."""
    panel = SplinePanel(np.zeros((11, 11, 3)))
    worst = 0.0
    for axis, x, lo, hi, continuity in (
        ("u", 0.5625, 0.25, 0.75, 2),
        ("v", 0.5625, 0.25, 0.75, 2),
        ("u", 0.53125, 0.25, 0.75, 2),
        ("v", 0.35, 0, 1, 1),
    ):
        old = panel._layout
        panel.edit_segment(axis, x, lo, hi, continuity=continuity, extend=continuity == 2)
        new = panel._layout
        identity = np.eye(len(old.factors))
        columns = {k: row for k, row in zip(old.factors, identity)}
        split = new.mesh.split({k: old.factors[k] * row for k, row in columns.items()})
        assert split.keys() == new.factors.keys()
        for i, cell in enumerate(panel.cells):
            parent = old.index.scalar(cell.u0, cell.v0, "++", panel.domain)
            keys = old.support[parent]
            before = extraction(keys, old.factors, cell).T @ np.array([columns[k] for k in keys])
            after = new.matrix(i).T @ np.array([split[k] / new.factors[k] for k in new.support[i]])
            worst = max(worst, abs(after - before).max())
    print("maximum transfer error in Bernstein coefficients", worst)
    assert worst < 5e-15


def check_sequences():
    """Probe anisotropic degrees, mixed edits, weight variation and stale geometry caches."""
    rng = np.random.default_rng(55442)
    accepted = changed = 0
    for degree in [(1, 2), (2, 3), (3, 3), (4, 3)]:
        for _ in range(4):
            shape = (6 + degree[0], 6 + degree[1])
            s = SplinePanel(
                rng.normal(size=(*shape, 3)), degree=degree, weights=rng.uniform(0.3, 3, shape)
            )
            uv = rng.random((2, 180))
            for step in range(18):
                d = int(rng.integers(2))
                endpoints = sorted({l.value for l in s.segments if l.axis != d})
                knots = [l.value for l in s.segments if l.axis == d and 0 < l.value < 1]
                lo, hi = sorted(rng.choice(endpoints, 2, replace=False))
                extend = step % 4 == 0
                x = rng.random() if extend else float(rng.choice(knots))
                order = degree[d] - 1 if extend else int(rng.integers(degree[d] + 1))
                before = s.point(*uv)
                try:
                    plan = s.plan_segment("uv"[d], x, lo, hi, continuity=order, extend=extend)
                except ValueError:
                    # Random requests include unsupported crossings and endpoints.
                    np.testing.assert_array_equal(s.point(*uv), before)
                    continue
                plan.apply(tolerance=plan.deviation_bound)
                distance = np.linalg.norm(s.point(*uv) - before, axis=1).max()
                assert distance <= plan.deviation_bound + 1e-12
                layout = s._layout
                for i, cell in enumerate(s.cells):
                    keys = layout.support[i]
                    assert len(keys) == layout.count
                    for u, v in keys:
                        assert u[0] <= cell.u0 < cell.u1 <= u[-1]
                        assert v[0] <= cell.v0 < cell.v1 <= v[-1]
                    assert abs(layout.matrix(i).sum(0) - 1).max() < 1e-12
                    assert layout.matrix(i).min() >= 0
                if plan.created:
                    k = int(rng.choice(plan.created))
                    s.set_control_point(k, s.control_points[k] + rng.normal(size=3) * 0.05)
                accepted += 1
                changed += bool(plan.affected_cells)
    print("288 proposals,", accepted, "accepted including", changed, "layout changes")
    assert changed > 75


if __name__ == "__main__":
    check_transfer()
    check_sequences()
