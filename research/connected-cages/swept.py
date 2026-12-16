"""Randomized comparisons of position and full-drag differential bounds."""

import argparse

import numpy as np
from verify import cube

from mesh_surf import SplineMesh, SplinePanel, plan_control_moves


def case(rng, kind):
    if kind == "panel":
        x, y = np.mgrid[:6, :6]
        points = np.stack([x, y, rng.normal(0, 0.05, x.shape)], axis=2)
        s = SplinePanel(points, weights=rng.uniform(0.8, 1.2, x.shape))
        s.plan_insertion(0.43, 0.57).apply()
        return s, [()], list(s.weights)
    if kind == "shared":
        s = SplineMesh(
            [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0.7)],
            [(0, 1, 2, 3), (1, 4, 2)],
            corner_rule="g2",
            weights=rng.uniform(0.8, 1.2, 5),
        )
        h = s.insert_edge_point(1, 2)
        s.set_weight(h, 1.2)
        ids = [h, s.set_crease(1, 2)]
        return s, [(i,) for i in range(7)], ids
    s = SplineMesh(*cube(), weights=rng.uniform(0.8, 1.2, 8), corner_rule=kind)
    ids = s.insert_segment(0, "u", 0.47, continuity=0).created
    s.set_weight(ids[9], 1.3)
    return s, [(0,)], ids


def audit():
    rng = np.random.default_rng(191)
    for kind in ("panel", "shared", "cubic", "regular", "g2"):
        clear = finite = shallow = refined = violations = 0
        for j in range(8):
            s, charts, ids = case(rng, kind)
            chosen = rng.choice(ids, size=min(len(ids), 6), replace=False)
            offsets = {int(i): rng.normal(0, 0.002 * 2 ** (j % 4), 3) for i in chosen}
            p = plan_control_moves(s, offsets, relative=True)
            first = p.check_motion(max_depth=1, max_angle=0.4)
            shallow += int(first.clear)
            report = p.check_motion(max_depth=3, max_angle=0.4)
            assert not first.clear or report.clear
            clear += int(report.clear)
            finite += int(np.isfinite(report.angle_upper))
            if not report.clear:
                retry = p.check_motion(max_depth=6, max_angle=0.4, max_probes=80)
                if retry.clear:
                    refined += 1
                else:
                    w = retry.witness
                    assert w is not None and w.reason == "angle" and w.value > 0.4
                    args = () if w.chart is None else (w.chart,)
                    assert w.fraction == 1 and p.normal_rotation(*args, *w.uv, side=w.side) > 0.4
                    violations += 1
            bound = p.position_bound()
            for chart in charts:
                u, v = rng.uniform(size=(2, 96))
                if kind not in ("panel", "shared"):
                    u, v = 0.25 + u / 2, 0.25 + v / 2
                    u[:4] = 0.47
                args = (*chart, u, v)
                for side in ("++", "-+"):
                    a = s.derivatives(*args, side=side)
                    b = p.derivatives(*args, side=side)
                    assert np.linalg.norm(a.point - b.point, axis=1).max() <= bound + 1e-12
                    ref = np.cross(a.du, a.dv)
                    norm2 = (ref * ref).sum(axis=1)
                    time = np.linspace(0, 1, 17)[:, None, None]
                    cross = np.cross(
                        (1 - time) * a.du + time * b.du, (1 - time) * a.dv + time * b.dv
                    )
                    dot = (cross * ref).sum(axis=2)
                    angle = np.arctan2(np.linalg.norm(np.cross(ref, cross), axis=2), dot)
                    assert angle.max() <= report.angle_upper + 1e-11
                    assert (dot / norm2).min() >= report.area_lower - 1e-11
        assert clear + refined + violations == 8
        print(
            kind,
            shallow,
            clear,
            finite,
            "of 8",
            "resolved at depth 6",
            refined,
            "witnesses",
            violations,
        )
        if kind == "panel":
            assert clear == 8


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    if parser.parse_args().audit:
        audit()
    else:
        parser.print_help()
