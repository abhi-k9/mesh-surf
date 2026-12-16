"""Weighted triangle-center motion and separation after nested local edits."""

import argparse

import numpy as np

from mesh_surf import SplineMesh, normal_cone, plan_control_moves


def example(level):
    s = SplineMesh(
        [(0, 0, 0), (1, 0, 0), (1, 1, 0.1), (0, 1, 0), (2, 0, 0.7)],
        [(0, 1, 2, 3), (1, 4, 2)],
        weights=[1, 0.8, 1.3, 0.75, 1],
    )
    for i in range(level):
        h = s.insert_face_point(1)
        s.set_control_point(h, s.control_points[h] + [0, 0, 1e-4 * 16**-i])
    return s, h


def audit():
    for level in (1, 2, 5, 8):
        s, h = example(level)
        opts = {"allow_poles": True, "split_profiles": True}
        rigid = plan_control_moves(s, {i: [0, 0, 0.001] for i in s.control_points}, relative=True)
        shift = rigid.check_motion(**opts)
        assert shift.clear and shift.angle_upper < 1e-3
        if level == 2:
            adaptive = rigid.check_motion(allow_poles=True, max_depth=9)
            assert adaptive.clear
            print("original reproduction", adaptive.boxes_checked, "boxes")
        # The corner is quadratic in spoke distance. Shrink the edit
        # by sixteen when shrinking the profile radius by four.
        move = plan_control_moves(s, {h: [0, 0, 1e-5 * 16.0 ** (1 - level)]}, relative=True)
        footprint = s.control_windows(h)
        assert move.affected_windows() == footprint
        assert {w.chart for w in footprint} == {f for f, _, _ in s.poles[0].sites}
        start = 1 - 4.0 ** (-level)
        for f, bounds in footprint:
            assert bounds == (start, 1, start, 1)
            assert s.basis(f, start, 1).get(h, 0) == 0
            assert s.basis(f, (start + 1) / 2, 1)[h] > 0
        report = move.check_motion(**opts, max_angle=0.05, min_area_ratio=0.95, max_boxes=48)
        assert report.boxes_checked == 48
        assert report.clear and not report.budget_exhausted
        grid = 1 - np.r_[0.0, np.geomspace(1e-10, 0.5, 60)]
        u, v = grid[:, None], grid
        peak = 0.0
        for chart, _, _ in s.poles[0].sites:
            cone = normal_cone(s, chart=chart, allow_poles=True)
            assert cone.bounded and not cone.regular
            n = s.normal(chart, u, v)
            angles = np.arctan2(np.linalg.norm(np.cross(n, cone.axis), axis=-1), n @ cone.axis)
            assert angles.max() <= cone.half_angle
            minima = move.fold_sample(chart, u, v, allow_poles=True)
            assert minima.ratio.min() >= report.area_lower
            peak = max(peak, float(move.normal_rotation(chart, u, v).max()))
        tight = move.check_motion(**opts, max_angle=0.05, min_area_ratio=0.95, tighten=True)
        assert peak <= tight.angle_upper <= report.angle_upper
        assert tight.area_lower >= report.area_lower
        assert tight.boxes_checked == report.boxes_checked
        # Model units. This is a separate question from the orientation check.
        contacts = move.check_collisions(
            include_neighbors=True, affected_only=True, tolerance=1e-12
        )
        assert contacts.clear
        print(
            f"handles {level}, boxes {report.boxes_checked}, sampled turn {peak:.8g}, upper {report.angle_upper:.8g}, tightened {tight.angle_upper:.8g}, pairs {contacts.pairs_checked}"
        )
        move.apply(guard=report, collision_guard=contacts)
        inverse = plan_control_moves(s, {i: -p for i, p in s.control_points.items()})
        assert not inverse.check_motion(**opts).clear


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    if parser.parse_args().audit:
        audit()
    else:
        parser.print_help()
