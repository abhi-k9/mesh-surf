"""Reproduce section accuracy, chart traversal and local detail checks."""

import argparse
from itertools import pairwise
from statistics import median
from time import perf_counter

import numpy as np
from intersections import loop, plane
from verify import cube

from mesh_surf import SplineMesh, SplinePanel, trace_intersections


def bowl(radius):
    """Plane z=0 cuts this polynomial graph in a circle."""

    def square(x):
        return x**2, x**2 - x, (1 - x) ** 2

    return SplinePanel(
        [
            [[i / 2, j / 2, x + y - radius**2] for j, y in enumerate(square(0.67))]
            for i, x in enumerate(square(0.33))
        ],
        degree=2,
    )


def cage(rule="g2"):
    return SplineMesh(*cube(), weights=np.linspace(0.7, 1.3, 8), corner_rule=rule)


def trace(a, b=None, **options):
    r = trace_intersections(a, b, **options)
    assert not r.issues and len(r.curves) == 1 and not r.search.truncated
    (curve,) = r.curves
    for left, right in pairwise(curve.spans):
        for field in ("first", "second"):
            p = getattr(left[-1], field)
            q = getattr(right[0], field)
            assert np.linalg.norm(np.subtract(p.point, q.point)) < 1e-10
    assert max(c.distance for s in curve.spans for c in s) <= 1e-8
    return r


def circle(radius, tol):
    r = trace(bowl(radius), plane(0), chord_tolerance=tol, max_steps=512)
    (c,) = r.curves
    assert c.closed
    (span,) = c.spans
    points = np.array([s.first.point[:2] for s in span]) - (0.33, 0.67)
    angle = np.unwrap(np.arctan2(points[:, 1], points[:, 0]))
    assert np.isclose(abs(angle[-1] - angle[0]), 2 * np.pi)
    mids = 0.5 * (points[:-1] + points[1:])
    sag = np.abs(radius - np.linalg.norm(mids, axis=1)).max()
    assert sag <= tol, (radius, tol, sag)
    return len(mids), sag


def benchmark():
    for tol in (1e-3, 1e-4, 1e-5):
        n, sag = circle(0.2, tol)
        print(f"Circle target {tol:g}, {n} chords, measured sag {sag:.4g}")
    for label, a, b in (("single cell", loop(), None), ("G2 section", cage(), plane(0.5))):
        r = trace(a, b)
        (c,) = r.curves
        n = sum(len(s) - 1 for s in c.spans)
        print(f"{label}, {len(r.search.contacts)} seeds, {len(c.spans)} spans, {n} chords")
        print(f"Max paired residual {max(q.distance for s in c.spans for q in s):.4g}")
        times = []
        for _ in range(5):
            start = perf_counter()
            trace(a, b)
            times.append((perf_counter() - start) * 1000)
        print(f"Warm median including discovery {median(times):.1f} ms")
        if b is None:
            assert c.start_reason == c.end_reason == "boundary"
            for hit in c.spans[0]:
                np.testing.assert_allclose(
                    sorted([hit.first.uv[0], hit.second.uv[0]]), [0.25, 0.75]
                )
        else:
            assert c.closed and {s[0].first.chart for s in c.spans} == {2, 3, 4, 5}


def audit():
    ratios = []
    for radius in np.geomspace(1e-5, 0.29, 25):
        for tol in radius * np.array([0.15, 0.05, 0.002]):
            _, sag = circle(radius, tol)
            ratios.append(sag / tol)
    print(f"{len(ratios)} circles, largest measured sag / target {max(ratios):.4g}")

    def centered(p, q):
        return SplinePanel(
            [[(i - 0.5) * p + (j - 0.5) * q for j in (0, 1)] for i in (0, 1)], degree=1
        )

    for p, q, s, t in np.random.default_rng(1).normal(size=(200, 4, 3)):
        (c,) = trace(centered(p, q), centered(s, t), max_steps=15).curves
        assert c.start_reason == c.end_reason == "boundary"
        for hit in (c.spans[0][0], c.spans[-1][-1]):
            assert {0, 1}.intersection(hit.first.uv + hit.second.uv)
    print("200 oblique plane pairs reached both boundaries")

    for rule in ("cubic", "regular", "g2"):
        m = cage(rule)
        for z in np.linspace(0.25, 0.75, 8):
            (c,) = trace(m, plane(z), chord_tolerance=1e-3, max_steps=125).curves
            assert c.closed
        print(f"{rule} closed all eight sections")

    m = SplineMesh([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [(0, 1, 2, 3)])
    for _ in range(6):
        h = m.insert_face_point(0)
    m.set_control_point(h, m.control_points[h] + [0, 0, 0.003])
    cutter = SplinePanel([[[i, 0.5, z] for z in (-1, 1)] for i in (0, 2)], degree=1)
    (c,) = trace(m, cutter, chord_tolerance=1e-5).curves
    peak = max(q.first.point[2] for q in c.spans[0])
    assert abs(peak - m.point(0, 0.5, 0.5)[2]) < 1e-14
    print(f"Sixth detail peak {peak:.6g}")


def figure(path):
    import matplotlib.pyplot as plt

    r = trace(cage(), plane(0.5))
    (c,) = r.curves
    # Rotate the closed list to put the first point on a seam.
    spans = [c.spans[-1] + c.spans[0][1:], *c.spans[1:-1]]
    assert [s[0].first.chart for s in spans] == [2, 4, 3, 5]
    ink, gray = "#152c41", "#506477"
    colors = ["#1269aa", "#c75320", "#008375", "#7850aa"]
    fig = plt.figure(figsize=(10.8, 5.95), facecolor="white")
    fig.text(
        0.055, 0.91, "One closed section across four charts", color=ink, fontsize=19, weight="bold"
    )
    fig.text(
        0.055,
        0.851,
        "A weighted G² cage cut at z = 0.5.  Matching letters mark the same point on a seam.",
        color=gray,
        fontsize=11.5,
    )
    fig.text(0.055, 0.76, "Model coordinates   (x, y)", color=ink, fontsize=13, weight="bold")
    fig.text(0.54, 0.76, "Chart coordinates   (u, v)", color=ink, fontsize=13, weight="bold")

    def axes(rect, ticks):
        ax = fig.add_axes(rect)
        ax.set(aspect="equal", xlim=(0, 1), ylim=(0, 1), xticks=ticks, yticks=ticks)
        ax.tick_params(colors=gray, labelsize=8, length=0, pad=5)
        for spine in ax.spines.values():
            spine.set_color("#b8c8d4")
        ax.set_axisbelow(True)
        ax.grid(color="#e0e7ec")
        return ax

    main = axes([0.056, 0.1, 0.390, 0.61], np.arange(5) * 0.25)
    seed_xy = np.array([hit.first.point[:2] for hit in r.search.contacts])
    main.scatter(*seed_xy.T, s=50, facecolors="white", edgecolors=ink, linewidths=1.4, zorder=4)
    main.text(
        0.5,
        0.54,
        "8 contact seeds",
        ha="center",
        va="center",
        color=ink,
        weight="bold",
        fontsize=12,
    )
    main.text(0.5, 0.46, "1 closed loop", ha="center", va="center", color=gray, fontsize=12)

    def mark(ax, point, label, offset):
        ax.scatter(*point, s=41, facecolor=ink, edgecolor="white", zorder=5, clip_on=False)
        ax.annotate(
            label,
            point,
            xytext=offset,
            textcoords="offset points",
            ha="center",
            va="center",
            color=ink,
            fontsize=10,
            weight="bold",
        )

    for i, (span, color) in enumerate(zip(spans, colors)):
        ax = axes([0.51 + 0.206 * (i % 2), 0.463 - 0.366 * (i // 2), 0.195, 0.246], [0, 0.5, 1])
        xy = np.array([q.first.point[:2] for q in span])
        uv = np.array([q.first.uv for q in span])
        main.plot(*xy.T, color=color, lw=3.6)
        ax.plot(*uv.T, color=color, lw=3)
        mark(main, xy[0], "ABCD"[i], [(-13, -12), (13, -12), (13, 12), (-13, 12)][i])
        for j, pt in enumerate((uv[0], uv[-1])):
            mark(ax, pt, "ABCDA"[i + j], np.where(pt == 1, -10, 10))
        ax.text(
            0.94,
            0.88,
            f"Chart {span[0].first.chart}",
            color=color,
            fontsize=10,
            weight="bold",
            transform=ax.transAxes,
            ha="right",
            va="top",
        )
    fig.savefig(path, dpi=165, bbox_inches="tight", pad_inches=0.28)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--figure")
    args = parser.parse_args()
    if args.figure:
        figure(args.figure)
    else:
        benchmark()
        if args.audit:
            audit()
