"""Check winding recovery, boundary loops, vertex links and mesh volume."""

import argparse
from statistics import median
from time import perf_counter

import numpy as np
from graph import examples
from intersections import plane
from isolation import circle, graph
from sync import pair

from mesh_surf import (
    TrimmedSurface,
    assemble_shell,
    check_shell,
    intersection_graph,
    surface_regions,
    synchronize_trims,
)


def torus(n, m):
    """Sample the angles around a circular centerline and its normal disk."""
    u, v = np.mgrid[:n, :m]
    a, b = (2 * np.pi / n) * u, (2 * np.pi / m) * v
    r = 2 + np.cos(b)
    xyz = np.stack((r * np.cos(a), r * np.sin(a), np.sin(b)), axis=2)
    p = u * m + v
    q = np.roll(p, -1, 0)
    faces = np.stack((p, q, np.roll(q, -1, 1), np.roll(p, -1, 1)), axis=2)
    triangles = faces[:, :, [0, 1, 2, 0, 2, 3]]
    return xyz.reshape(-1, 3), triangles.reshape(-1, 3)


def annulus():
    xyz, faces = torus(36, 16)
    # Project just the upper half onto the plane.
    xyz[:, 2] = 0
    sheet = check_shell(xyz, faces.reshape(36, 16, 2, 3)[:, :8].reshape(-1, 3))
    assert not sheet.issues and not sheet.watertight
    assert len(sheet.components) == 1 and sheet.components[0].genus == 0
    assert len(sheet.boundary_loops) == 2 and len(sheet.boundary_edges) == 72
    areas = []
    for loop in sheet.boundary_loops:
        x, y = sheet.vertices[list(loop), :2].T
        areas.append((x[:-1] @ y[1:] - y[:-1] @ x[1:]) / 2)
    assert min(areas) < 0 < max(areas)
    return sheet


def pinch():
    base = plane(0)
    cutter = list(examples(stretch=4))[2][1]
    g = intersection_graph(base, cutter, chord_tolerance=0.0004, max_depth=6)
    partition = surface_regions(base, g)
    outside = TrimmedSurface(base, partition, keep=partition.locate(0.1, 0.1))
    shell = assemble_shell(outside.tessellate())
    (issue,) = shell.issues
    assert issue.reason == "disconnected_fan" and not shell.boundary_loops
    (v,) = issue.vertices
    np.testing.assert_allclose(shell.vertices[v], [0.5, 0.5, 0], atol=1e-10)
    return shell


def audit():
    rng = np.random.default_rng(173)
    for n in (12, 48, 96, 192, 300):
        vertices, expected = torus(n, n)
        exact = (n * np.sin(2 * np.pi / n)) ** 2
        times = []
        for _ in range(3):
            rng.shuffle(expected)
            mask = rng.random(len(expected)) < 0.5
            triangles = expected.copy()
            triangles[mask] = triangles[mask, ::-1]
            start = perf_counter()
            shell = check_shell(vertices, triangles)
            times.append(1000 * (perf_counter() - start))
            (c,) = shell.components
            assert c.watertight and c.genus == 1 and c.euler_characteristic == 0
            np.testing.assert_array_equal(shell.flipped, mask)
            np.testing.assert_array_equal(shell.triangles, expected)
            np.testing.assert_allclose(c.volume, exact, atol=0, rtol=1e-12)
        print(f"Torus   {len(expected):6d} triangles    V={c.volume:.8f}    {median(times):.2f} ms")
    center, radius = (0.48, 0.53), 0.32
    views, _ = pair(graph(1.75 * circle(*center, radius)), plane(0), (center, center))
    exact = 1.75 * np.pi * radius**4 / 2
    previous = 1.0
    print(f"Analytic cap    V={exact:.12f}")
    for tol in (0.008, 0.002, 0.0005, 0.000125):
        result = synchronize_trims(*views, gap_tolerance=tol / 4, chord_tolerance=tol)
        shell = assemble_shell(result)
        (c,) = shell.components
        assert c.watertight and c.euler_characteristic == 2 and c.genus == 0
        error = abs(c.volume / exact - 1)
        assert error < previous
        previous = error
        print(
            f"Cap   {tol:g}   {len(c.faces):6d} triangles   V={c.volume:.10f}   error={error:.5%}"
        )
    assert previous < 0.0005
    print("Annulus loop lengths", [len(ring) - 1 for ring in annulus().boundary_loops])
    print("Trim defect", pinch().issues[0])


def figure(path):
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.colors import LinearSegmentedColormap

    ink, sea, amber, red = "#143350", "#077d78", "#c65b0a", "#b02e43"
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.35))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.19, top=0.8, wspace=0.13)
    cmap = LinearSegmentedColormap.from_list("torus", [ink, sea, "#afe9d9"])
    shell = check_shell(*torus(44, 24))
    faces = shell.vertices[shell.triangles]
    a, b, c = faces.transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    cos, sin = np.cos(0.85), np.sin(0.85)
    rotation = np.array([[1, 0, 0], [0, cos, -sin], [0, sin, cos]])
    projected = faces @ rotation
    order = np.argsort(projected[:, :, 2].mean(axis=1))
    shade = (normal[order] @ [-0.48, 0.12, 0.85] + 1) / 2
    axes[0].add_collection(
        PolyCollection(
            projected[order, :, :2], facecolors=cmap(shade), edgecolors=ink, linewidths=0.26
        )
    )
    for ax, report in zip(axes[1:], [annulus(), pinch()], strict=True):
        xy = report.vertices[:, :2]
        ax.add_collection(
            PolyCollection(
                xy[report.triangles], facecolors="#d5ede9", edgecolors="#88bcb8", linewidths=0.4
            )
        )
        ax.add_collection(LineCollection(xy[report.boundary_edges], color=amber, linewidths=1.7))
        for issue in report.issues:
            x, y = xy[issue.vertices[0]]
            ax.scatter(x, y, s=120, edgecolors="white", color=red, zorder=5, linewidths=1.7)
    labels = [
        ("Closed torus", "One handle, no free edges", sea),
        ("Open annulus", "Two oriented boundary loops", amber),
        ("Pinched trim", "Two vertex fans at the crossing", red),
    ]
    for ax, (name, caption, color) in zip(axes, labels, strict=True):
        ax.set_aspect("equal")
        ax.autoscale_view()
        ax.margins(0.035)
        ax.set_axis_off()
        x = ax.get_position().x0 + ax.get_position().width / 2
        fig.text(x, 0.88, name, color=ink, ha="center", weight="bold", size=15)
        fig.text(x, 0.09, caption, color=color, ha="center", size=12)
    fig.savefig(path, dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--figure")
    args = parser.parse_args()
    if args.audit:
        audit()
    if args.figure:
        figure(args.figure)
    if not (args.audit or args.figure):
        parser.print_help()
