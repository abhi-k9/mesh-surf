"""Measure the effect of C0 constraints on an off-center ridge."""

import argparse

import numpy as np
from intersections import plane

from mesh_surf import SplinePanel, TrimmedSurface, intersection_graph, surface_regions


def whole(s):
    return TrimmedSurface(s, surface_regions(s, intersection_graph(s, plane(-2))), keep=0)


def audit():
    k = 0.37
    s = SplinePanel(
        [[[x, y, z] for y in (0, 1)] for x, z in ((0, 0), (k, 1), (1, 0))],
        degree=1,
        knots=([0, 0, k, 1, 1], [0, 0, 1, 1]),
    )
    view = whole(s)
    for conform in (False, True):
        m = view.tessellate(
            chord_tolerance=0.01, bounded=True, normals=True, conform_creases=conform
        )
        u = m.uv[..., 0]
        crossings = np.count_nonzero((u.min(axis=1) < k) & (u.max(axis=1) > k))
        assert not m.truncated and m.error_bound <= 0.01
        if conform:
            assert crossings == 0 and m.error_bound < 1e-10
            assert len(np.unique(m.corner_normals[u == k], axis=0)) == 2
        print(f"{conform=}  {len(u)} triangles  {crossings} crossings  bound {m.error_bound:.5g}")

    for n in (3, 5, 9):
        panel = SplinePanel([[[x, y, 0] for y in range(n)] for x in range(n)], degree=1)
        count = 2 * (n - 1) ** 2
        mesh = whole(panel).tessellate(conform_creases=True, max_triangles=count, max_depth=0)
        assert not mesh.truncated and len(mesh.triangles) == count
        print(f"{n} by {n} grid  {count} triangles")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    if parser.parse_args().audit:
        audit()
    else:
        parser.print_help()
