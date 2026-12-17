"""Verify the scope and cost of repeated local edits."""

import argparse

import numpy as np
from nested import example

from mesh_surf import (
    CollisionIndex,
    InfluenceField,
    MotionIndex,
    SplinePanel,
    plan_control_moves,
)


def panel(n):
    x, y = np.mgrid[:n, :n]
    return SplinePanel(
        np.stack((x, y, 0.01 * np.sin(x + y)), axis=-1), degree=2, weights=1 + 0.08 * np.cos(x)
    )


def trial(s, h, amount):
    return plan_control_moves(s, {h: [0, 0, amount]}, relative=True)


def mixed_checks():
    for level in (2, 5):
        s, h = example(level)
        c = CollisionIndex(s)
        motion = MotionIndex(s)
        for dz in (-1, 1):
            move = trial(s, h, dz * 1e-5 * 16 ** (1 - level))
            opts = {"allow_poles": True, "split_profiles": True}
            a = move.check_motion(**opts)
            b = move.check_motion(**opts, motion_index=motion)
            assert a == b and b.clear and b.covers(move)
            assert motion.cell_count == 3
            x = move.clearance(affected_only=True)
            y = move.clearance(affected_only=True, self_index=c)
            assert x.lower <= y.upper and y.lower <= x.upper and not y.empty
        print(level, "nested handles,", motion.cell_count, "source cells")


def sensitivities():
    s, h = example(3)
    ids = (1, h)
    field = InfluenceField(s, ids)
    direction = np.array([0.02, -0.01, 0.03])

    def normals(step):
        m = plan_control_moves(s, {i: step * direction for i in ids}, relative=True)
        return m.normal(*sites)

    step = 1e-5
    for f in (4, 5, 6):
        sites = (f, np.array([0.67, 0.86, 0.994]), np.array([0.72, 0.93, 0.988]))
        measured = (normals(step) - normals(-step)) / (2 * step)
        predicted = field.normal_jacobian(*sites) @ direction
        np.testing.assert_allclose(measured, predicted, rtol=1e-5, atol=1e-8)


def audit():
    sensitivities()
    mixed_checks()
    for n in (8, 16, 32):
        s = panel(n)
        h = (n // 2) * (n + 1)
        c = CollisionIndex(s)
        local = trial(s, h, 0.01)
        a = local.check_collisions(affected_only=True, include_neighbors=True)
        b = local.check_collisions(affected_only=True, include_neighbors=True, self_index=c)
        assert a.clear == b.clear and a.pairs_checked == b.pairs_checked
        boxes = local.swept_bounds(affected_only=True, self_index=c)
        assert len(boxes) == 9 and c.cell_count == (n - 2) ** 2
        print(
            n,
            "controls per axis,",
            c.cell_count,
            "cells,",
            len(boxes),
            "moving,",
            b.pairs_checked,
            "pairs, clear",
            b.clear,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.audit:
        audit()
    else:
        parser.print_help()
