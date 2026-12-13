"""Direct projection against analytic interior, boundary and competing minima."""

import argparse
from functools import reduce
from statistics import median
from time import perf_counter

import numpy as np
from intersections import plane
from isolation import circle, graph, line, product
from numpy.polynomial import Polynomial
from queries import bowl_cases

from mesh_surf import (
    TrimmedSurface,
    intersection_graph,
    project_trimmed,
    surface_regions,
)


def cap():
    for tol, n, views, points, foot, seed in bowl_cases():
        initial = views[0].point(*seed.uv.T)
        elapsed = []
        for _ in range(3):
            start = perf_counter()
            r = project_trimmed(views, points, seed=seed, tolerance=1e-12)
            elapsed.append(perf_counter() - start)
        assert r.converged.all() and (r.sources == 0).all() and not r.on_boundary.any()
        before = np.linalg.norm(initial - foot, axis=1).max()
        after = np.linalg.norm(r.closest - foot, axis=1).max()
        error = abs(r.distance - 0.025).max()
        assert after < 1.1e-12 and error < 1e-14
        print(
            f"Bowl {tol:g}  {n} triangles  seed {before:.6g}  refined {after:.6g}  distance {error:.6g}  steps {r.iterations.max()}  {1000 * median(elapsed):.1f} ms"
        )
        yield tol, before, after


def boundary():
    """Separate the error due to tracing a trim from the projection error."""
    center = np.array([0.48, 0.53])
    radius = 0.32
    sheet = plane(0)
    cutter = graph(circle(*center, radius))
    a = np.arange(256) * 2 * np.pi / 256
    radial = np.column_stack((np.cos(a), np.sin(a)))
    points = np.column_stack((center + 0.18 * radial, np.full(len(a), 0.04)))
    for tol in (0.002, 0.0005, 0.000125):
        cuts = intersection_graph(sheet, cutter, chord_tolerance=tol)
        report = surface_regions(sheet, cuts)
        view = TrimmedSurface(sheet, report, keep=report.locate(0, 0))
        ring = np.asarray(view.regions[0].pieces[0].holes[0])
        edges = np.diff(ring, axis=0)
        offset = points[:, None, :2] - ring[:-1]
        t = (offset * edges).sum(axis=2) / (edges**2).sum(axis=1)
        delta = offset - np.clip(t, 0, 1)[:, :, None] * edges
        reference = np.hypot(np.linalg.norm(delta, axis=2).min(axis=1), 0.04)
        r = project_trimmed(view, points, tolerance=1e-12)
        assert r.converged.all() and r.on_boundary.all()
        polygon = abs(reference - r.distance).max()
        analytic = abs(np.hypot(radius - 0.18, 0.04) - r.distance).max()
        assert polygon < 1e-13
        print(
            f"Hole {tol:g}  {len(edges)} edges  distance error vs polygon {polygon:.4g}  vs circle {analytic:.6g}"
        )


def wave(zeros, scale):
    coeffs = scale * reduce(product, map(line, zeros))
    s = graph(coeffs)
    report = surface_regions(s, intersection_graph(s, plane(-4)))
    return TrimmedSurface(s, report, keep=0), scale * Polynomial.fromroots(zeros)


def reference(z, p):
    # y is in the unit interval, so the minimizing v equals y. Enumerate
    # stationary points of the remaining polynomial and both endpoints.
    x, _, h = p
    roots = (Polynomial([-x, 1]) + (z - h) * z.deriv()).roots()
    u = np.r_[0.0, 1.0, [w.real for w in roots if abs(w.imag) < 1e-9 and 0 < w.real < 1]]
    return np.hypot(u - x, z(u) - h).min()


CUBIC = (0.15, 0.5, 0.85), 16
QUINTIC = (0.07, 0.25, 0.48, 0.74, 0.94), 256


def competing():
    p = np.random.default_rng(37).uniform([0, 0, -0.5], [1, 1, 0.5], (512, 3))
    for spec in (CUBIC, QUINTIC):
        view, z = wave(*spec)
        exact = np.array([reference(z, q) for q in p])
        for depth in (0, 1, 2, None):
            result = project_trimmed(view, p, depth=depth)
            error = abs(result.distance - exact)
            missed = error > 1e-9
            if depth is None:
                assert result.converged.all() and error.max() < 1e-12
            print(
                f"Degree {z.degree()}  depth {depth}  misses {missed.sum()}  locally converged misses {(missed & result.converged).sum()}  max {error.max():.6g}"
            )


def figure(path, results):
    import matplotlib.pyplot as plt

    ink, teal, red = "#15344f", "#007974", "#bd4b23"
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.6, 4.7))
    fig.subplots_adjust(left=0.064, right=0.976, top=0.826, bottom=0.175, wspace=0.30)
    view, z = wave(*CUBIC)
    q = np.array([0.96, 0.54, 0.38])
    u = np.linspace(0, 1, 501)
    left.plot(u, z(u), lw=2.3, color=ink)
    for depth, color, label, pos in (
        (0, red, "Local minimum", (0.248, 0.358)),
        (None, teal, "Closest point", (0.64, 0.478)),
    ):
        p = project_trimmed(view, q, depth=depth).closest
        left.plot([q[0], p[0]], [q[2], p[2]], color=color, ls="--", lw=1.6)
        left.scatter(p[0], p[2], color=color, edgecolor="white", s=67, zorder=4)
        left.annotate(
            label,
            (p[0], p[2]),
            xytext=pos,
            fontsize=10.5,
            color=color,
            weight="bold",
            arrowprops={"arrowstyle": "-", "color": color, "lw": 1.1, "shrinkB": 7},
        )
    left.scatter(q[0], q[2], s=50, c=ink, marker="D", zorder=5)
    left.annotate(
        "Query",
        (q[0], q[2]),
        xytext=(1.044, 0.235),
        ha="right",
        color=ink,
        fontsize=10,
        arrowprops={"arrowstyle": "-", "color": ink, "shrinkB": 6},
    )
    left.set(xlim=(-0.03, 1.06), ylim=(-0.33, 0.57), xlabel="X position", ylabel="Z position")
    tol, before, after = np.array(results).T
    for series, label, color, marker in (
        (before, "Interpolated UV", red, "o"),
        (after, "Refined UV", teal, "s"),
    ):
        right.plot(range(len(tol)), series, color=color, lw=2.2, label=label, marker=marker)
    right.set_yscale("log")
    right.set_ylim(1e-14, 1)
    right.set_yticks([1e-12, 1e-9, 1e-6, 1e-3, 1])
    right.set_xticks(range(len(tol)), [f"{t:g}" for t in tol])
    right.set_xlabel("Chord tolerance")
    right.set_ylabel("Maximum position error in model units")
    right.legend(loc="center left", fontsize=10.5, frameon=False, labelcolor=ink)
    for ax, title in (
        (left, "Two minima on a cubic section"),
        (right, "Closest points on the capped bowl"),
    ):
        ax.set_title(title, pad=18, color=ink, weight="bold", fontsize=14)
        ax.grid(axis="y", lw=0.65, color="#dbe4ec")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#a0b3be")
        ax.tick_params(colors=ink, length=3, labelsize=9)
        for axis in (ax.xaxis, ax.yaxis):
            axis.label.set_color(ink)
            axis.labelpad = 7
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--figure")
    args = parser.parse_args()
    if args.audit or args.figure:
        results = list(cap())
        if args.audit:
            boundary()
            competing()
        if args.figure:
            figure(args.figure, results)
    else:
        parser.print_help()
