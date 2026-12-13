"""Compare mesh residuals against analytic spline graphs under exact translations."""

import argparse
from collections import Counter

import numpy as np

from mesh_surf import SplinePanel, TrimmedSurface, intersection_graph, surface_regions

H = 2.0**-12
OFFSETS = (0.0, 2.0**32, 2.0**36, 2.0**38, 2.0**39, 2.0**40)
TOLERANCES = (0.125, 0.375, 0.55)


def strip(offset, heights):
    """All control coordinates and translations are exactly representable."""
    x = np.linspace(0, 96, len(heights))
    net = [[[a, b, z] for b in (0, 96)] for a, z in zip(x, heights, strict=True)]
    s = SplinePanel(offset + H * np.array(net), degree=(len(x) - 1, 1))
    tool = SplinePanel([[[i, j, -2] for j in (0, 1)] for i in (0, 1)], degree=1)
    return TrimmedSurface(s, surface_regions(s, intersection_graph(s, tool)), keep=0)


def extrema(mesh, offset, rise):
    """Per-triangle vertex, probe and continuous maxima in units of H."""
    xyz = (mesh.vertices[mesh.triangles] - offset) / H
    # Dyadic UVs keep x and y exact throughout this sweep.
    np.testing.assert_array_equal(xyz[..., :2], 96 * mesh.uv)
    u = mesh.uv[..., 0]
    end = 2 * rise * u * (1 - u) - xyz[..., 2]
    other = end[:, [1, 2, 0]]
    curvature = 2 * rise * (u - u[:, [1, 2, 0]]) ** 2
    corners = np.abs(end).max(axis=1)
    mid = (end + other) / 2 + curvature / 4
    center = end.mean(axis=1) + curvature.sum(axis=1) / 9
    sampled = np.maximum.reduce((corners, np.abs(mid).max(axis=1), np.abs(center)))
    # At fixed u the residual is affine in v. Optimize each edge quadratic.
    t = np.divide(other - end, 2 * curvature, out=np.zeros_like(end), where=curvature > 0)
    t = np.clip(0.5 + t, 0, 1)
    peak = end + t * (other - end + curvature * (1 - t))
    return corners, sampled, np.maximum(corners, peak.max(axis=1))


def reference(mesh, offset, rise):
    return tuple(x.max() for x in extrema(mesh, offset, rise))


def sweep(offset, check):
    stats = Counter()
    delta = 0.0
    for rise in range(1, 33):
        face = strip(offset, (0, rise, 0))
        for tol in TOLERANCES:
            m = face.tessellate(chord_tolerance=tol * H, max_depth=5)
            corners, sampled, peak = reference(m, offset, rise)
            diff = abs(m.max_error / H - sampled)
            delta = max(delta, diff)
            stats["misreported"] += int(diff > 1e-11)
            stats["accepted"] += int(not m.truncated)
            stats["false_pass"] += int(not m.truncated and sampled > tol + 1e-11)
            stats["missed_peak"] += int(not m.truncated and sampled <= tol + 1e-11 < peak)
            if check:
                np.testing.assert_allclose(
                    [m.max_vertex_error / H, m.max_error / H],
                    [corners, sampled],
                    rtol=0,
                    atol=1e-11,
                )
                assert m.truncated == (m.reason is not None)
                if m.truncated:
                    assert m.reason in ("position_precision", "depth_limit")
                    assert (m.reason == "position_precision") == (corners > tol)
                    stats[m.reason] += 1
                else:
                    assert sampled <= tol + 1e-11
    print(f"offset {offset:g}  worst reporting error {delta:.4g} H  {dict(stats)}")
    return stats


def examples(check):
    arch = strip(2.0**40, (0, 1, 0))
    small = strip(0.0, (0, 1, 0))
    first = arch.tessellate(chord_tolerance=H / 8, max_depth=0)
    far, near = (s.tessellate(chord_tolerance=H / 8) for s in (arch, small))
    cubic = strip(0.0, (0, 1, -1, 0)).tessellate(chord_tolerance=H / 4)
    print("Arch residuals in H", [float(m.max_error / H) for m in (first, far, near)])
    print(f"Cubic in H  sampled {cubic.max_error / H:g}  continuous {np.sqrt(3) / 6:g}")
    if check:
        assert first.reason == "depth_limit" and far.reason == "position_precision"
        assert not near.truncated
        np.testing.assert_allclose([m.max_error / H for m in (first, far, near)], [0.5, 0.5, 0.125])
        assert not cubic.truncated and len(cubic.triangles) == 2
        np.testing.assert_allclose(cubic.max_error / H, 2 / 9)
        assert cubic.max_error / H < 0.25 < np.sqrt(3) / 6
    return near, far


def figure(path, near, far):
    import matplotlib.pyplot as plt

    ink, teal, red = "#15344f", "#007974", "#bd4b23"
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.82, bottom=0.17, wspace=0.27)
    u = np.linspace(0, 1, 401)
    left.set_title("An arch lost to rounding", color=ink, loc="left", weight="bold", pad=24)
    left.text(
        0, 1.035, "Same controls translated by an exact offset", transform=left.transAxes, color=ink
    )
    left.plot(u, 2 * u * (1 - u), color=ink, lw=2.4, label="Quadratic spline")
    for m, offset, color, label in (
        (near, 0, teal, "Mesh near zero"),
        (far, 2.0**40, red, r"Mesh at $2^{40}$"),
    ):
        coords = (m.vertices - offset) / H
        x, indices = np.unique(coords[:, 0], return_index=True)
        left.plot(x / 96, coords[indices, 2], "o--", lw=2, ms=6, color=color, label=label)
    left.annotate(
        "",
        xy=(0.5, 0.49),
        xytext=(0.5, 0.01),
        arrowprops={"arrowstyle": "<->", "color": red, "lw": 1.4},
    )
    left.text(0.52, 0.207, "0.5 h", color=red, weight="bold")
    left.set(ylim=(-0.15, 0.54), yticks=np.arange(0, 0.51, 0.1), ylabel="Height above origin  /  h")
    left.legend(
        loc="lower center", ncol=3, frameon=False, fontsize=9, columnspacing=1.2, labelcolor=ink
    )

    right.set_title("A peak between samples", color=ink, loc="left", weight="bold", pad=24)
    right.text(
        0,
        1.035,
        "Cubic spline compared with two flat triangles",
        transform=right.transAxes,
        color=ink,
    )
    sites = np.array([0, 1 / 3, 1 / 2, 2 / 3, 1])
    peak = (3 - np.sqrt(3)) / 6
    right.axhspan(0, 0.25, facecolor=teal, alpha=0.08)
    right.axhline(0.25, ls="--", color=teal, lw=1.4)
    right.plot(u, np.abs(3 * u * (1 - u) * (1 - 2 * u)), color=ink, lw=2.4)
    right.scatter(
        sites, np.abs(3 * sites * (1 - sites) * (1 - 2 * sites)), color=teal, s=46, zorder=3
    )
    right.scatter([peak, 1 - peak], [np.sqrt(3) / 6] * 2, color=red, s=46, zorder=3)
    right.text(0.5, 0.304, "True peak  0.289 h", color=red, ha="center", weight="bold")
    right.text(0.5, 0.26, "Tolerance  0.25 h", color=teal, ha="center")
    right.annotate(
        "Sampled peak\n0.222 h",
        xy=(1 / 3, 2 / 9),
        xytext=(0.227, 0.127),
        ha="center",
        color=teal,
        weight="bold",
        arrowprops={"arrowstyle": "->", "color": teal},
    )
    right.set(ylim=(-0.015, 0.335), ylabel="Absolute residual  /  h")
    for ax in (left, right):
        ax.set(xlabel="Parameter u", xlim=(-0.025, 1.025))
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=ink, length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfe8ef", lw=0.8)
        for axis in (ax.xaxis, ax.yaxis):
            axis.label.set_color(ink)
            axis.labelpad = 8
    fig.savefig(path, dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--baseline", action="store_true", help="measure an older installation")
    parser.add_argument("--figure")
    args = parser.parse_args()
    if args.audit or args.baseline:
        counts = [sweep(o, not args.baseline) for o in OFFSETS]
        print("Total", dict(sum(counts, Counter())))
    if args.audit or args.baseline or args.figure:
        meshes = examples(not args.baseline)
        if args.figure:
            figure(args.figure, *meshes)
    else:
        parser.print_help()
