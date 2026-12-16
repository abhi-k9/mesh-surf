"""Compare full-path enclosures with independent analytic and grid observations."""

import argparse

import numpy as np
from verify import cube

from mesh_surf import SplineMesh, SplinePanel, plan_point_move, plan_point_moves


def audit():
    s = SplinePanel([[[i, j, 0] for j in range(2)] for i in range(2)], degree=1)
    sites = [(i, j) for i in range(2) for j in range(2)]
    for sign in (-1, 1):
        p = plan_point_moves(s, sites, [[sign * i, sign * j, 0] for i, j in sites])
        r = p.check_motion(max_probes=1)
        assert r.clear == (sign == 1)
        if sign < 0:
            assert r.witness.fraction == 0.5 and p.normal_rotation(0.4, 0.5) == 0

    # An affine movement whose largest normal turn occurs halfway through.
    q = plan_point_moves(s, sites, [[-i - j, i - j, i] for i, j in sites])
    result = q.check_motion(max_angle=0.81)
    assert result.clear and np.pi / 4 <= result.angle_upper <= 0.81
    print("quarter", result.angle_upper)
    cut = q.limit_motion(max_angle=0.7, steps=12)
    # Before t=1/2, tan(angle)=t / hypot(1-2t,t).
    exact = 1 / (2 + np.sqrt(1 / np.tan(0.7) ** 2 - 1))
    assert 0 < cut.fraction <= exact and exact - cut.fraction < 0.002
    print("turn limit", cut.fraction, exact, cut.boxes_checked)
    for cap in (1, 4, 9, 13):
        limited = plan_point_move(s, (1, 1), [-2, 0, 0], relative=True).limit_motion(
            steps=12, total_boxes=cap, min_area_ratio=0.25
        )
        assert limited.check.clear and limited.boxes_checked <= cap
        assert limited.fraction < 0.375
        print("area limit", cap, limited.fraction)

    u, v = np.mgrid[0.25:0.75:49j, 0.25:0.75:49j]
    for rule in ("cubic", "regular", "g2"):
        s = SplineMesh(*cube(), weights=np.linspace(0.8, 1.2, 8), corner_rule=rule)
        ids = s.insert_segment(0, "u", 0.47).created
        site = 0, 0.47, 0.5
        p = plan_point_move(s, site, 0.005 * s.normal(*site), relative=True, controls=ids)
        a = s.frame(0, u, v)
        b = p.frame(0, u, v)
        peak = 0
        floor = 1
        initial = np.cross(a.du, a.dv)
        for t in np.linspace(0, 1, 17):
            n = np.cross(a.du + t * (b.du - a.du), a.dv + t * (b.dv - a.dv))
            x = np.sum(n * initial, axis=2)
            y = np.linalg.norm(np.cross(initial, n), axis=2)
            floor = min(floor, (x / np.sum(initial**2, axis=2)).min())
            peak = max(peak, np.arctan2(y, x).max())
        for depth in (0, 1, 3):
            r = p.check_motion(max_angle=0.15, min_area_ratio=0.75, max_depth=depth)
            assert r.angle_upper + 1e-12 >= peak and r.area_lower <= floor + 1e-12
            print(
                rule,
                depth,
                r.boxes_checked,
                r.clear,
                *(f"{x:.5g}" for x in (floor, r.area_lower, peak, r.angle_upper)),
            )

        assert r.clear
        p.apply(guard=r)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    if parser.parse_args().audit:
        audit()
    else:
        parser.print_help()
