"""Measure gaps on a rational straight cut and verify shared cap connectivity."""

import argparse
from collections import Counter
from statistics import median
from time import perf_counter

import numpy as np
from intersections import plane
from isolation import circle, graph

from mesh_surf import (
    SplinePanel,
    TrimmedSurface,
    intersection_graph,
    surface_regions,
    synchronize_trims,
)


def pair(a, b, points):
    g = intersection_graph(a, b, chord_tolerance=0.005)
    result = []
    for surface, side, point in zip((a, b), ("first", "second"), points, strict=True):
        r = surface_regions(surface, g, side=side)
        assert not r.issues, r.issues
        (i,) = r.locate(*point)
        result.append(TrimmedSurface(surface, r, keep=i))
    return result, g


def wall(k):
    b = SplinePanel(
        [[[u, 0.4, v - 0.5] for v in (0, 1)] for u in (0, 1)], weights=[[1, 1], [k, k]], degree=1
    )
    return pair(plane(0), b, ((0.2, 0.2), (0.2, 0.7)))


def exact(span, k):
    """Maximum |x(s)-u(s)| per chord, including the two endpoints."""
    u = np.array([p.first.uv[0] for p in span])
    s = np.array([p.second.uv[0] for p in span])
    slope = np.diff(u) / np.diff(s)
    stationary = (np.sqrt(k / slope) - 1) / (k - 1)
    mid = np.clip(stationary, np.minimum(s[:-1], s[1:]), np.maximum(s[:-1], s[1:]))
    t = np.stack((s[:-1], mid, s[1:]))
    gap = k * t / (1 + (k - 1) * t) - (u[:-1] + slope * (t - s[:-1]))
    return u, abs(gap).max(axis=0)


def cap():
    center = (0.48, 0.53)
    a = graph(1.75 * circle(*center, 0.32))
    inputs, _ = pair(a, plane(0), (center, center))
    result = synchronize_trims(*inputs, gap_tolerance=0.002, chord_tolerance=0.008)
    assert not result.issues, result.issues
    return result


def audit():
    views, g = wall(3)
    x, errors = exact(g.edges[0].spans[0], 3)
    print(f"Initial graph   {len(x) - 1} segments   exact gap {errors.max():.10g}")
    for tolerance in (0.005, 0.001, 0.00025, 0.0001, 0.000025):
        times = []
        for _ in range(3):
            start = perf_counter()
            result = synchronize_trims(*views, gap_tolerance=tolerance, chord_tolerance=0.005)
            times.append(1000 * (perf_counter() - start))
        assert not result.issues, result.issues
        (seam,) = result.seams
        x, errors = exact(seam.spans[0], 3)
        assert seam.max_gap <= tolerance and seam.max_gap <= errors.max() + 1e-12
        assert errors.max() < 1.01 * tolerance
        assert seam.vertex_gap < 1e-8
        print(
            f"{tolerance:g}   {len(x) - 1} segments   vertices {seam.vertex_gap:.5g}   probes {seam.max_gap:.9g}   exact {errors.max():.9g}   {median(times):.2f} ms"
        )
    worst = 0.0
    for k in (0.35, 0.6, 1.2, 2, 3, 5):
        views, _ = wall(k)
        for reverse in (False, True):
            if reverse:
                views, _ = pair(views[1].surface, views[0].surface, ((0.2, 0.7), (0.2, 0.2)))
            result = synchronize_trims(*views, gap_tolerance=0.0003, chord_tolerance=0.003)
            assert not result.issues, result.issues
            (seam,) = result.seams
            (span,) = seam.spans
            if reverse:
                x = np.array([p.second.uv[0] for p in span])
                s = np.array([p.first.uv[0] for p in span])
            else:
                x = np.array([p.first.uv[0] for p in span])
                s = np.array([p.second.uv[0] for p in span])
            t = np.linspace(0, 1, 257)[:, None]
            u = x[:-1] + t * np.diff(x)
            v = s[:-1] + t * np.diff(s)
            measured = abs(u - k * v / (1 + (k - 1) * v)).max()
            assert measured < 0.000303
            worst = max(worst, measured)
    print("12 wall queries, largest dense gap", worst)
    result = cap()
    a, b = result.first, result.second
    assert a.vertices is b.vertices
    (seam,) = result.seams
    assert seam.first_forward == seam.second_forward
    assert seam.vertices[0] == seam.vertices[-1]
    triangles = np.vstack((a.triangles, b.triangles[:, ::-1]))
    edges = Counter(zip(triangles.ravel(), triangles[:, [1, 2, 0]].ravel()))
    assert all(edges[j, i] == n == 1 for (i, j), n in edges.items())
    v, e, f = len(a.vertices), len(edges) // 2, len(triangles)
    assert v - e + f == 2
    print(
        f"Cap   {len(seam.vertices) - 1} seam vertices   V={v}, E={e}, F={f}, gap={seam.max_gap:.6g}"
    )


def figure(path):
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LinearSegmentedColormap

    ink, sea, amber, slate = "#143350", "#077d78", "#cf6917", "#5d7186"
    fig, (left, mid, right) = plt.subplots(1, 3, figsize=(13.4, 4.2))
    fig.subplots_adjust(left=0.062, right=0.99, bottom=0.2, top=0.81, wspace=0.36)
    for ax in (left, mid):
        ax.tick_params(labelsize=9, colors=slate, length=3)
        ax.grid(axis="y", lw=0.6, color="#dce5ed")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#92a4b5")
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_axisbelow(True)
    x = np.linspace(0, 1, 501)
    left.plot(x, x, lw=2.5, color=ink, label="Plane")
    left.plot(x, 3 * x / (1 + 2 * x), lw=2.5, color=sea, label="Weighted wall")
    left.plot([0.25, 0.25, 0.5, 0.5], [0, 0.5, 0.5, 0], "--", lw=1.3, color=amber)
    left.scatter([0.25, 0.5], [0.5, 0.5], s=45, edgecolor="white", c=amber, zorder=3)
    left.set_ylim(0, 1.03)
    left.set_ylabel("Position along cut", color=ink)
    left.set_xlabel("Native parameter", color=ink, labelpad=7)
    left.legend(frameon=False, fontsize=9, loc="lower right")
    views, g = wall(3)
    result = synchronize_trims(*views, gap_tolerance=0.0001, chord_tolerance=0.005)
    for span, color, label in [
        (g.edges[0].spans[0], amber, "Original"),
        (result.seams[0].spans[0], sea, "Synchronized"),
    ]:
        x, errors = exact(span, 3)
        mid.stairs(errors, x, baseline=None, lw=1.75, color=color, label=label)
    mid.axhline(0.0001, color=ink, lw=1.1, ls="--", label="Target")
    mid.set_yscale("log")
    mid.set_ylim(1e-5, 0.009)
    mid.set_ylabel("Maximum gap per segment", color=ink, labelpad=3)
    mid.set_xlabel("Position along cut", color=ink, labelpad=7)
    mid.legend(
        frameon=False,
        fontsize=9,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        columnspacing=1.1,
        handlelength=1.3,
    )
    result = cap()
    ids = list(result.seams[0].vertices[:-1])
    xyz = result.first.vertices
    top = np.column_stack((xyz[:, 0], 0.34 * (xyz[:, 1] - 0.53) + 0.19))
    bottom = np.column_stack((xyz[:, 0], 0.34 * (xyz[:, 1] - 0.53) + 1.15 * xyz[:, 2] - 0.13))
    for i in ids[::3]:
        right.plot(*np.array([top[i], bottom[i]]).T, color="#bfcbd6", lw=0.8, ls="--", zorder=0)
    cmap = LinearSegmentedColormap.from_list("bowl", ["#2d6f88", "#87d0c2", "#bce5d7"])
    for mesh, points, lid in [(result.first, bottom, False), (result.second, top, True)]:
        tri = mesh.triangles
        depth = xyz[tri, 1].mean(axis=1)
        order = np.argsort(-depth)
        face = "#deecfb" if lid else cmap(1 + xyz[tri[order], 2].mean(axis=1) / 0.18)
        right.add_collection(
            PolyCollection(points[tri[order]], facecolor=face, edgecolor=ink, lw=0.33)
        )
        right.plot(*points[ids + [ids[0]]].T, color=ink, lw=1.5)
        right.scatter(*points[ids].T, s=16, c="#ffb650", edgecolor=ink, lw=0.55, zorder=4)
    right.set(aspect="equal", xlim=(0.135, 0.825), ylim=(-0.38, 0.33))
    right.axis("off")
    right.text(
        0.5,
        -0.13,
        "Lid lifted to show matching vertices",
        transform=right.transAxes,
        ha="center",
        color=ink,
        fontsize=10,
    )
    for ax, title in zip(
        (left, mid, right),
        ("Two parameter speeds", "Gap along the same line", "One shared rim"),
        strict=True,
    ):
        ax.set_title(title, pad=34, color=ink, fontsize=14, weight="bold")
    fig.savefig(path, dpi=170, bbox_inches="tight", pad_inches=0.21)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--figure")
    args = parser.parse_args()
    if args.audit or not args.figure:
        audit()
    if args.figure:
        figure(args.figure)
