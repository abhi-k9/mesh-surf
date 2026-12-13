"""Compare paired trace gap bounds with continuous rational and polynomial extrema."""

import argparse
from collections import Counter
from dataclasses import replace
from itertools import pairwise
from statistics import median
from time import perf_counter

import numpy as np
from intersections import plane
from sync import exact, pair, wall

from mesh_surf import (
    SplinePanel,
    TrimmedSurface,
    intersection_graph,
    surface_regions,
    synchronize_trims,
)


def checked(views, target, chord=0.02, **options):
    report = synchronize_trims(
        *views, gap_tolerance=target, chord_tolerance=chord, bounded=True, **options
    )
    assert not report.issues, report.issues
    assert report.max_gap <= report.gap_bound <= target
    assert report.max_chord_error <= report.chord_bound <= chord
    assert report.first.vertices is report.second.vertices
    assert max(report.first.error_bound, report.second.error_bound) <= chord
    (seam,) = report.seams
    assert len(seam.gap_bounds) == len(seam.chord_bounds) == len(seam.vertices) - 1
    return seam


def weighted():
    views, g = wall(3)
    (span,) = g.edges[0].spans
    x, gaps = exact(span, 3)
    n = len(x) - 1
    worst = gaps.argmax()
    sampled = synchronize_trims(*views, gap_tolerance=0.004533, chord_tolerance=0.02)
    assert sampled.max_gap < 0.004533 < gaps.max()
    print(f"Initial {n} chords  sampled {sampled.max_gap:.10g}  actual {gaps.max():.10g}")
    tight = checked(views, 0.00454, max_segments=n)
    assert np.all(gaps <= tight.gap_bounds)
    blocked = synchronize_trims(
        *views, gap_tolerance=0.004535, chord_tolerance=0.02, max_segments=n, bounded=True
    )
    (issue,) = blocked.issues
    assert issue.chord == worst and issue.reason == "segment_limit"
    assert issue.gap < 0.004535 < gaps.max() <= issue.gap_bound
    print(f"Fixed budget  measured {issue.gap:.10g}  bound {issue.gap_bound:.10g}")
    refined = checked(views, 0.004533)
    x, errors = exact(refined.spans[0], 3)
    assert np.all(errors <= refined.gap_bounds)
    print(
        f"Refined {len(x) - 1} chords  measured {refined.max_gap:.10g}  "
        f"actual {errors.max():.10g}  bound {refined.gap_bound:.10g}"
    )
    return span[worst : worst + 2], issue


def sweep():
    total = Counter()
    for target in (0.004533, 0.001, 0.00025, 0.0001):
        count = 0
        max_slack = 0.0
        for k in (0.25, 0.35, 0.6, 0.9, 1.2, 2, 3, 5):
            direct, _ = wall(k)
            for reverse in (False, True):
                if reverse:
                    views, _ = pair(direct[1].surface, direct[0].surface, ((0.2, 0.7), (0.2, 0.2)))
                else:
                    views = direct
                seam = checked(views, target)
                (span,) = seam.spans
                if reverse:
                    span = tuple(replace(p, first=p.second, second=p.first) for p in span)
                _, truth = exact(span, k)
                assert np.all(truth <= seam.gap_bounds)
                assert truth.max() <= target
                max_slack = max(max_slack, (seam.gap_bound - truth.max()) / target)
                count += len(truth)
                total["pairs"] += 1
        total["chords"] += count
        print(
            f"Target {target:g}  {count} chords  largest excess over peak / target {max_slack:.5g}"
        )
    print("Totals", dict(total))


def timings():
    views, _ = wall(3)
    for tol in (0.004533, 0.00025):
        for bounded in (False, True):
            times = []
            for _ in range(5):
                start = perf_counter()
                r = synchronize_trims(
                    *views, gap_tolerance=tol, chord_tolerance=0.02, bounded=bounded
                )
                times.append(1000 * (perf_counter() - start))
                assert not r.issues
            print(
                f"Full sync {tol:g}  bounded {bounded}  {len(r.seams[0].vertices) - 1} chords  "
                f"median {median(times):.2f} ms"
            )


def quintic(wall_side):
    controls = (0, 14 / 64, 23 / 64, 41 / 64, 50 / 64, 1)
    net = [[[x, 0.5, v - 0.5] if wall_side else [x, v, 0] for v in (0, 1)] for x in controls]
    return SplinePanel(net, degree=(5, 1))


def polynomial():
    """Use one graph chord to isolate the blind spot at all five probe sites."""
    a, b = plane(0), quintic(True)
    g = intersection_graph(a, b)
    (e,) = g.edges
    (span,) = e.spans
    g = replace(g, edges=(replace(e, spans=((span[0], span[-1]),)),))
    views = []
    for s, side, p in ((a, "first", (0.2, 0.1)), (b, "second", (0.2, 0.7))):
        regions = surface_regions(s, g, side=side)
        views.append(TrimmedSurface(s, regions, keep=regions.locate(*p)))
    sampled = synchronize_trims(*views, gap_tolerance=0.001, chord_tolerance=0.05)
    assert sampled.max_gap < 1e-13
    seam = checked(views, 0.001, 0.05)
    f = np.polynomial.Polynomial.fromroots(np.arange(5) / 4)
    initial = abs(f(f.deriv().roots())).max()
    u, s = np.array([(p.first.uv[0], p.second.uv[0]) for p in seam.spans[0]]).T
    true = []
    for i, m in enumerate(np.diff(u) / np.diff(s)):
        # x(s) = s + f(s). Subtract the linear correspondence on the plane.
        d = f + np.polynomial.Polynomial([m * s[i] - u[i], 1 - m])
        low, high = sorted(s[i : i + 2])
        points = [
            low,
            high,
            *(r.real for r in d.deriv().roots() if np.isreal(r) and low < r.real < high),
        ]
        true.append(abs(d(np.array(points))).max())
    assert np.all(np.array(true) <= seam.gap_bounds)
    print(
        f"Quintic initial {initial:.10g}  {len(true)} refined chords  "
        f"actual {max(true):.10g}  bound {seam.gap_bound:.10g}"
    )
    return f


def extrema(s, x):
    """Maximum difference between the quintic and each stored straight edge."""
    poly = np.polynomial.Polynomial
    f = poly.fromroots(np.arange(5) / 4) + poly([0, 1])
    peaks = np.abs(f(s) - x).max(axis=1)
    for i, ((a, b), (p, q)) in enumerate(zip(s, x, strict=True)):
        if a == b:
            continue
        m = (q - p) / (b - a)
        d = f - poly([p - m * a, m])
        lo, hi = sorted((a, b))
        for root in d.deriv().roots():
            if np.isreal(root) and lo < root.real < hi:
                peaks[i] = max(peaks[i], abs(d(root.real)))
    return peaks


def verify_mesh(mesh, wall_side):
    # On a line of constant u the residual is affine. Its norm attains
    # a maximum on a triangle edge. Include transverse endpoint roundoff.
    u, v = mesh.uv.transpose(2, 0, 1)
    xyz = mesh.vertices[mesh.triangles]
    expected = np.stack(
        (np.full_like(v, 0.5), v - 0.5) if wall_side else (v, np.zeros_like(v)), axis=2
    )
    transverse = np.linalg.norm(xyz[..., 1:] - expected, axis=2).max(axis=1)
    edges = [0, 1, 1, 2, 2, 0]
    peak = extrema(u[:, edges].reshape(-1, 2), xyz[:, edges, 0].reshape(-1, 2))
    actual = np.hypot(peak.reshape(-1, 3).max(axis=1), transverse)
    assert np.all(actual <= mesh.error_bounds)
    return actual.max()


def check_protected(views, target):
    report = synchronize_trims(*views, chord_tolerance=target, bounded=True)
    assert not report.issues, report.issues
    (seam,) = report.seams
    x = report.first.vertices[list(seam.vertices), 0]
    for side in ("first", "second"):
        u = np.array([getattr(p, side).uv[0] for p in seam.spans[0]])
        truth = extrema(np.column_stack((u[:-1], u[1:])), np.column_stack((x[:-1], x[1:])))
        assert np.all(truth <= seam.chord_bounds)
    assert report.max_chord_error <= report.chord_bound <= target
    meshes = (report.first, report.second)
    peak = max(verify_mesh(mesh, i) for i, mesh in enumerate(meshes))
    bound = max(mesh.error_bound for mesh in meshes)
    assert peak <= bound <= target
    print(
        f"Target {target:g}  {len(x) - 1} chords  triangles {[len(m.triangles) for m in meshes]}  "
        f"actual {peak:.10g}  bound {bound:.10g}"
    )
    return report


def protected():
    """The gap and the deviation of either trace from a straight chord differ."""
    views, g = pair(quintic(False), quintic(True), ((0.2, 0.1), (0.2, 0.7)))
    f = np.polynomial.Polynomial.fromroots(np.arange(5) / 4)
    s = np.array([p.first.uv[0] for p in g.edges[0].spans[0]])
    peaks = []
    for a, b in pairwise(s):
        slope = (f(b) - f(a)) / (b - a)
        d = f - np.polynomial.Polynomial([f(a) - slope * a, slope])
        lo, hi = sorted((a, b))
        peaks.extend(abs(d(r.real)) for r in d.deriv().roots() if np.isreal(r) and lo < r.real < hi)
    t = np.arange(5) / 4
    xx = s[:-1, None] * (1 - t) + s[1:, None] * t
    sampled = np.abs(f(xx) - f(s[:-1, None]) * (1 - t) - f(s[1:, None]) * t).max()
    assert sampled < 0.001665 < max(peaks)
    fixed = synchronize_trims(
        *views, max_segments=len(s) - 1, chord_tolerance=0.001677, bounded=True
    )
    (issue,) = fixed.issues
    assert issue.reason == "segment_limit" and issue.gap_bound <= 0.0001
    assert issue.error < 0.001677 < max(peaks) <= issue.chord_bound
    print(f"Fixed seam  measured {issue.error:.10g}  bound {issue.chord_bound:.10g}")
    print(f"Original {len(s) - 1} chords  sampled {sampled:.10g}  actual {max(peaks):.10g}")
    report = check_protected(views, 0.001665)
    assert len(report.seams[0].chord_bounds) == 10
    for target in (0.001679, 0.00168, 0.002):
        kept = check_protected(views, target)
        assert kept.views[0]._report._graph is g
        assert len(kept.seams[0].chord_bounds) == 8
    check_protected(views, 0.0001)


def figure(path, edge, issue, f):
    import matplotlib.pyplot as plt

    ink, teal, red = "#15344f", "#007974", "#bd4b23"
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.6, 4.65))
    fig.subplots_adjust(left=0.066, right=0.98, bottom=0.17, top=0.80, wspace=0.235)
    a.set_title("Five probes miss a separation", loc="left", color=ink, weight="bold", pad=26)
    a.text(0, 1.045, "Single chord on the degree-five wall", transform=a.transAxes, color=ink)
    t = np.linspace(0, 1, 801)
    a.axhspan(0, 1, color=teal, alpha=0.08)
    a.axhline(1, ls="--", lw=1.4, color=red)
    a.text(0.5, 1.12, "Tolerance", color=red, ha="center")
    a.plot(t, abs(f(t)) * 1000, color=ink, lw=2.2)
    a.scatter(np.arange(5) / 4, np.zeros(5), s=44, zorder=3, color=teal)
    a.scatter([0.35], [2.65], s=44, color=teal)
    a.text(0.38, 2.65, "Original probes", va="center", color=teal, weight="bold")
    a.text(0.5, 3.2, "True peak  0.003546", ha="center", color=ink, weight="bold")
    a.set(xlabel="Chord fraction", xlim=(-0.022, 1.022), ylim=(-0.18, 3.88), ylabel="Gap  ×  10³")
    b.set_title("A peak between adjacent probes", loc="left", color=ink, weight="bold", pad=26)
    b.text(
        0,
        1.045,
        "Rational wall, enlarged view of the limiting chord",
        transform=b.transAxes,
        color=ink,
    )
    left, right = edge

    def separation(t):
        u = (1 - t) * left.first.uv[0] + t * right.first.uv[0]
        s = (1 - t) * left.second.uv[0] + t * right.second.uv[0]
        return abs(3 * s / (1 + 2 * s) - u) * 1e6

    x = np.linspace(0.447, 0.515, 501)
    b.axhline(4535, ls="--", lw=1.4, color=red)
    b.text(0.448, 4535.3, "Tolerance", color=red)
    b.axhline(issue.gap_bound * 1e6, color=teal, lw=1.65)
    b.text(0.448, issue.gap_bound * 1e6 + 0.39, "Upper bound", color=teal, weight="bold")
    b.plot(x, separation(x), color=ink, lw=2.3)
    ids = np.array([15 / 32, 0.5])
    b.scatter(ids, separation(ids), s=55, color=teal, zorder=3)
    b.text(0.473, 4531.94, "Extra probe", ha="center", color=teal)
    b.text(0.494, 4528.63, "Midpoint", ha="center", color=teal)
    b.fill_between(x, 4535, separation(x), where=separation(x) > 4535, color=red, alpha=0.27)
    b.set(
        xlabel="Chord fraction",
        xlim=(0.447, 0.515),
        ylim=(4527.5, 4539.4),
        ylabel="Gap  ×  10⁶",
        yticks=[4528, 4530, 4532, 4534, 4536, 4538],
    )
    for ax in (a, b):
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=ink, length=0, pad=6)
        ax.grid(axis="y", color="#dfe8ef", lw=0.8)
        ax.set_axisbelow(True)
        for axis in (ax.xaxis, ax.yaxis):
            axis.label.set_color(ink)
            axis.labelpad = 8
    fig.savefig(path, dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--figure")
    args = parser.parse_args()
    if args.audit or args.figure:
        edge, issue = weighted()
        f = polynomial()
        if args.audit:
            sweep()
            timings()
            protected()
        if args.figure:
            figure(args.figure, edge, issue, f)
    else:
        parser.print_help()
