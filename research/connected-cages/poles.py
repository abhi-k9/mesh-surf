"""Exercise injectivity around weighted extraordinary vertices."""

import argparse

import numpy as np

from mesh_surf import SiteEditor, SplineMesh, normal_cone, plan_control_moves


def fan(n):
    theta = np.arange(n) * 2 * np.pi / n
    spokes = np.column_stack([np.cos(theta), np.sin(theta), 0.08 * np.cos(2 * theta)])
    outer = spokes + np.roll(spokes, -1, axis=0)
    vertices = np.vstack((np.zeros(3), spokes, outer))
    faces = [(0, 1 + i, 1 + i + n, 1 + (i + 1) % n) for i in range(n)]
    return SplineMesh(vertices, faces, weights=np.linspace(0.9, 1.1, 2 * n + 1))


def aim(s, n):
    """Aim one pole and compare every chart against its angular enclosure."""
    (pole,) = s.poles
    assert pole.valence == n and pole.kind == "vertex"
    site = pole.sites[0]
    target = s.normal(*site) + [0.01, 0.01, 0]
    target /= np.linalg.norm(target)
    move = SiteEditor(s, site, allow_poles=True).plan_normal(target)
    guard = move.check_motion(allow_poles=True, max_depth=1, max_angle=0.1, min_area_ratio=0.95)
    assert guard.clear
    grid = np.r_[0, np.geomspace(1e-10, 0.5, 12)]
    widest = 0.0
    for chart, u, v in pole.sites:
        assert u == v == 0
        frame = move.tangent_frame(chart, u, v)
        np.testing.assert_allclose(frame.normal, target, atol=1e-12, rtol=0)
        np.testing.assert_allclose(frame.point, s.point(*site), atol=1e-12, rtol=0)
        cone = normal_cone(s, (0, 0.5, 0, 0.5), chart=chart, allow_poles=True)
        assert cone.bounded and not cone.regular
        field = s.normal(chart, grid[:, None], grid)
        angles = np.arctan2(np.linalg.norm(np.cross(field, cone.axis), axis=-1), field @ cone.axis)
        assert angles.max() <= cone.half_angle
        assert move.normal_rotation(chart, grid[:, None], grid).max() <= guard.angle_upper
        widest = max(widest, cone.half_angle)
    print(
        f"valence {n}, minimum area ratio {guard.area_lower:.6f}, turn {guard.angle_upper:.6f}, widest cone {widest:.6f}"
    )


def audit():
    for n in (3, 5, 6, 7, 8, 12):
        s = fan(n)
        aim(s, n)
        move = plan_control_moves(s, {0: [0.01, 0, 0.01]}, relative=True)
        report = move.check_collisions(include_neighbors=True, max_depth=2, affected_only=True)
        assert not report.truncated and report.clear
        print(n, report.clear, len(report.unresolved), report.pairs_checked)
        backwards = plan_control_moves(s, {i: -x for i, x in s.control_points.items()})
        assert not backwards.check_collisions(include_neighbors=True).clear
        assert not backwards.check_motion(allow_poles=True).clear


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    if parser.parse_args().audit:
        audit()
    else:
        parser.print_help()
