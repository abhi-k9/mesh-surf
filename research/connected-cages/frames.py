"""Compare first-order surface frames with separate derivative and normal calls."""

import argparse
from statistics import median
from time import perf_counter

import numpy as np
from cell_groups import mixed, panel
from intersections import plane
from isolation import circle, graph
from sync import pair

from mesh_surf import (
    SplinePanel,
    TrimmedSurface,
    assemble_shell,
    classify_solid,
    intersection_graph,
    surface_regions,
    synchronize_trims,
)


def audit():
    mesh = mixed()
    grid = panel(10)
    uv = np.random.default_rng(154).uniform(0.25, 0.75, (2, 4096))
    for name, s, args in (
        ("panel", grid.surface, tuple(uv)),
        ("chart", mesh.surface, (2, *uv)),
        ("trim", mesh, (2, *uv)),
    ):

        def separate(s=s, args=args):
            return (*s.derivatives(*args)[:3], s.normal(*args))

        def combined(s=s, args=args):
            return s.frame(*args)

        expected = separate()
        result = combined()
        np.testing.assert_allclose(result, expected, atol=2e-12, rtol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(result.normal, axis=1), 1, atol=1e-13, rtol=0)
        methods = (separate, combined)
        times = {m: [] for m in methods}
        for i in range(7):
            for m in methods[:: 1 if i % 2 == 0 else -1]:
                start = perf_counter()
                m()
                times[m].append(1000 * (perf_counter() - start))
        print(
            f"{name}  separate {median(times[separate]):.3f} ms "
            f"combined {median(times[combined]):.3f} ms  max change {np.max(np.abs(np.asarray(result) - expected)):.4g}"
        )


def corners():
    ridge = SplinePanel(
        [[[x, y, z] for y in (0, 1)] for x, z in ((0, 0), (0.5, 1), (1, 0))], degree=1
    )
    regions = surface_regions(ridge, intersection_graph(ridge, plane(-2)))
    mesh = TrimmedSurface(ridge, regions, keep=0).tessellate(bounded=True, normals=True)
    assert not mesh.truncated
    expected = np.array([[-2.0, 0.0, 1.0], [2.0, 0.0, 1.0]]) / np.sqrt(5.0)
    ridge_normals = mesh.corner_normals[mesh.uv[..., 0] == 0.5]
    np.testing.assert_allclose(np.unique(ridge_normals, axis=0), expected, atol=1e-13)
    center = (0.48, 0.53)
    views, _ = pair(graph(1.75 * circle(*center, 0.32)), plane(0), (center, center))
    result = synchronize_trims(
        *views, gap_tolerance=0.002, chord_tolerance=0.008, normals=True, bounded=True
    )
    assert not result.issues
    shell = assemble_shell(result)
    solid = classify_solid(shell)
    assert solid.valid
    # Compare each oriented corner against the exact quadratic gradient
    # or the plane normal. The solid is above the bowl and below the lid.
    x, y = solid.uv.transpose(2, 0, 1)
    exact = np.zeros_like(solid.corner_normals)
    exact[..., 2] = 1.0
    basin = shell.sources == 0
    exact[basin, :, 0] = 3.5 * (x[basin] - center[0])
    exact[basin, :, 1] = 3.5 * (y[basin] - center[1])
    exact[basin, :, 2] = -1.0
    exact /= np.linalg.norm(exact, axis=2, keepdims=True)
    peak = np.max(np.linalg.norm(solid.corner_normals - exact, axis=2))
    assert peak < 1e-12
    print(f"Ridge normals {expected.tolist()}  solid corners {x.size}  max vector error {peak:.4g}")


def crossing():
    """Measure triangles spanning an off-center crease despite a positional pass."""
    knot = 0.37
    ridge = SplinePanel(
        [[[x, y, z] for y in (0, 1)] for x, z in ((0, 0), (knot, 1), (1, 0))],
        degree=1,
        knots=([0, 0, knot, 1, 1], [0, 0, 1, 1]),
    )
    regions = surface_regions(ridge, intersection_graph(ridge, plane(-2)))
    mesh = TrimmedSurface(ridge, regions, keep=0).tessellate(
        chord_tolerance=0.01, bounded=True, normals=True
    )
    assert not mesh.truncated and mesh.error_bound <= 0.01
    u = mesh.uv[..., 0]
    count = np.count_nonzero((u.min(axis=1) < knot) & (u.max(axis=1) > knot))
    left, right = (ridge.normal(knot, 0.5, side=side) for side in ("-+", "++"))
    angle = np.degrees(np.arccos(np.clip(left @ right, -1, 1)))
    print(
        f"Ridge at {knot}  {count} of {len(u)} triangles cross the knot  "
        f"bound {mesh.error_bound:.6g}  normal angle {angle:.4f} degrees"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    if parser.parse_args().audit:
        audit()
        corners()
        crossing()
    else:
        parser.print_help()
