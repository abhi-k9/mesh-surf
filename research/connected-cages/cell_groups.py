"""Measure the benefit of keeping cell groups together on edited surfaces."""

import argparse
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
from intersections import plane
from trim import detail

from mesh_surf import (
    SplineMesh,
    SplinePanel,
    TrimmedSurface,
    _cell_bounds,
    _tessellation_bounds,
    intersection_graph,
    surface_regions,
)


def mixed():
    s = SplineMesh(
        [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0.5)],
        [(0, 1, 2, 3), (1, 4, 2)],
        corner_rule="g2",
    )
    handle = s.set_crease(1, 2)
    s.set_control_point(handle, [1, 0.5, 0.125])
    s.set_weight(handle, 1.25)
    for chart in (0, 2):
        keys = s.insert_segment(chart, "u", 0.39).created
        h = max(keys, key=lambda i: s.basis(chart, 0.625, 0.5).get(i, 0))
        s.set_control_point(h, s.control_points[h] + [0, 0, 0.7])
        s.set_weight(h, 1.125)
    regions = surface_regions(s, intersection_graph(s, plane(-2)))
    return TrimmedSurface(s, regions, keep=0)


def panel(n):
    u, v = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij")
    s = SplinePanel(
        np.stack([u, v, 0.08 * np.sin(u * 4) * np.cos(v * 6)], axis=2), weights=1 + 0.2 * u * v
    )
    regions = surface_regions(s, intersection_graph(s, plane(-2)))
    return TrimmedSurface(s, regions, keep=0)


def separate(cells, low, high):
    # Reference with the same geometry and just one cell per call.
    for roots, nets, source in cells:
        for i in range(len(roots)):
            fields = {k: v[i : i + 1] for k, v in nets.items()}
            context = source._replace(scales=source.scales[i : i + 1])
            yield from _cell_bounds.overlaps([(roots[i : i + 1], fields, context)], low, high)


def check(view, mesh):
    assert not mesh.truncated
    weights = np.random.default_rng(733).dirichlet([1.0, 1.0, 1.0], size=64)
    for chart in np.unique(mesh.charts):
        rows = mesh.charts == chart
        uv = weights @ mesh.uv[rows]
        stored = weights @ mesh.vertices[mesh.triangles[rows]]
        args = () if chart == -1 else (chart,)
        exact = view.surface.point(*args, *uv.transpose(2, 0, 1))
        residual = np.hypot.reduce(exact - stored, axis=2).max(axis=1)
        assert np.all(residual <= mesh.error_bounds[rows] + 1e-13)


def compare(view, target):
    def run(method):
        count = 0

        def instrument(*args):
            nonlocal count
            for item in method(*args):
                count += 1
                yield item

        with patch.object(_tessellation_bounds, "overlaps", instrument):
            start = perf_counter()
            mesh = view.tessellate(chord_tolerance=target, bounded=True)
            return mesh, count, 1000 * (perf_counter() - start)

    methods = (separate, _cell_bounds.overlaps)
    reference, _, _ = run(separate)
    check(view, reference)
    times = {m: [] for m in methods}
    counts = {}
    for i in range(3):
        for m in methods[:: 1 if i % 2 == 0 else -1]:
            mesh, counts[m], ms = run(m)
            assert not mesh.truncated and mesh.error_bound <= target
            for key in ("triangles", "vertices", "uv", "charts", "regions", "boundary_edges"):
                np.testing.assert_array_equal(getattr(mesh, key), getattr(reference, key))
            np.testing.assert_allclose(
                mesh.error_bounds, reference.error_bounds, atol=1e-13, rtol=1e-12
            )
            times[m].append(ms)
    print(
        f"{len(reference.triangles)} triangles  groups {[counts[m] for m in methods]}  "
        f"median ms {[round(median(times[m]), 2) for m in methods]}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    if parser.parse_args().audit:
        compare(detail(), 0.003)
        compare(mixed(), 0.02)
        compare(panel(10), 0.008)
        compare(panel(19), 0.008)
    else:
        parser.print_help()
