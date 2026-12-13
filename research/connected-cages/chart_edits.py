"""Reproducible round trips and displacement checks for compact chart edits."""

import argparse

import numpy as np
from verify import cube

from mesh_surf import RefinementError, SplineMesh


def audit():
    mixed = ([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0.7)], [(0, 1, 2, 3), (1, 4, 2)])
    u, v = np.mgrid[0:1:101j, 0:1:101j]
    for f, (points, faces) in [(0, cube()), (4, mixed)]:
        for rule in ("cubic", "regular", "g2"):
            s = SplineMesh(
                points, faces, weights=np.linspace(0.8, 1.2, len(points)), corner_rule=rule
            )
            other = s.point(1, u, v)
            s.insert_segment(f, "u", 0.5)
            i = max(s.chart_knots(f), key=lambda k: s.basis(f, 0.5, 0.5).get(k, 0))
            s.set_weight(i, 1.25)
            s.set_control_point(i, s.control_points[i] + [0, 0, 0.05])
            before = s.derivatives(f, u, v)
            line = (f, "v", 0.47, 0.375, 0.625)
            s.insert_segment(*line, continuity=0)
            for order in (1, 2, 3):
                s.edit_segment(*line, continuity=order)
            err = max(abs(a - b).max() for a, b in zip(before, s.derivatives(f, u, v)))
            assert err < 2e-11

            ids = s.insert_segment(*line, continuity=0).created
            j = max(ids, key=lambda k: s.basis(f, 0.5, 0.47).get(k, 0))
            s.set_control_point(j, s.control_points[j] + [0, 0, 0.1])
            s.set_weight(j, 1.13)
            old = s.point(f, u, v)
            plan = s.plan_segment(*line, continuity=3)
            try:
                plan.apply()
            except RefinementError:
                assert not plan.stale
            else:
                raise AssertionError("accepted a lossy edit at zero tolerance")
            plan.apply(tolerance=plan.deviation_bound)
            distance = np.linalg.norm(old - s.point(f, u, v), axis=2).max()
            assert 0 < distance <= plan.deviation_bound < 1.3 * distance
            assert np.array_equal(other, s.point(1, u, v))
            print(
                f,
                rule,
                f"{err:.3g}",
                f"{distance:.6g}",
                f"{plan.deviation_bound:.6g}",
                f"{plan.deviation_bound / distance:.3g}",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    if parser.parse_args().audit:
        audit()
    else:
        parser.print_help()
