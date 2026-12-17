"""Verify the scope and cost of repeated local edits."""

import argparse

import numpy as np

from mesh_surf import CollisionIndex, SplinePanel, plan_control_moves


def panel(n):
    x, y = np.mgrid[:n, :n]
    return SplinePanel(
        np.stack((x, y, 0.01 * np.sin(x + y)), axis=-1), degree=2, weights=1 + 0.08 * np.cos(x)
    )


def trial(s, h, amount):
    return plan_control_moves(s, {h: [0, 0, amount]}, relative=True)


def audit():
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
