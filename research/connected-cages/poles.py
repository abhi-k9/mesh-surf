"""Exercise injectivity around weighted extraordinary vertices."""

import argparse

import numpy as np

from mesh_surf import SplineMesh, plan_control_moves


def fan(n):
    theta = np.arange(n) * 2 * np.pi / n
    spokes = np.column_stack([np.cos(theta), np.sin(theta), 0.08 * np.cos(2 * theta)])
    outer = spokes + np.roll(spokes, -1, axis=0)
    vertices = np.vstack((np.zeros(3), spokes, outer))
    faces = [(0, 1 + i, 1 + i + n, 1 + (i + 1) % n) for i in range(n)]
    return SplineMesh(vertices, faces, weights=np.linspace(0.9, 1.1, 2 * n + 1))


def audit():
    for n in (3, 5, 6, 7, 8, 12):
        s = fan(n)
        move = plan_control_moves(s, {0: [0.01, 0, 0.01]}, relative=True)
        report = move.check_collisions(include_neighbors=True, max_depth=2, affected_only=True)
        assert not report.truncated and (n > 7 or report.clear)
        print(n, report.clear, len(report.unresolved), report.pairs_checked)
        backwards = plan_control_moves(s, {i: -x for i, x in s.control_points.items()})
        assert not backwards.check_collisions(include_neighbors=True).clear


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    if parser.parse_args().audit:
        audit()
    else:
        parser.print_help()
