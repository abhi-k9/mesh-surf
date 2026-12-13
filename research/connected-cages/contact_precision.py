"""Translated contact decisions, singular sites and intersection curves."""

import argparse
from decimal import Decimal, localcontext

import numpy as np

from mesh_surf import (
    SplinePanel,
    TrimmedSurface,
    intersection_graph,
    intersections,
    singular_intersections,
    surface_regions,
    synchronize_trims,
    trace_intersections,
)

H = 2.0**-12


def panel(offset, net):
    p = np.asarray(net)
    return SplinePanel(offset + H * p, degree=(len(p) - 1, len(p[0]) - 1))


def ramp(offset, rise, base):
    return panel(offset, [[[16 * i, 16 * j, rise * i + base] for j in (0, 1)] for i in (0, 1)])


def measured(hit, rise, sign):
    """Reconstruct separation from the two UV pairs without evaluating a spline."""
    with localcontext() as ctx:
        ctx.prec = 70
        u, v, s, t = map(Decimal.from_float, hit.first.uv + hit.second.uv)
        dx = 16 * (u - s)
        dy = 16 * (v - t)
        dz = rise * (u - s) - sign
        return float((dx * dx + dy * dy + dz * dz).sqrt()) * H


def sweep(k, check):
    """Vary slope, order and tolerance with exactly representable inputs."""
    passed = false_hits = invalid = undecided = false_clear = 0
    errors, rounded = [], []
    for rise in range(1, 32, 2):
        first, second = (ramp(2.0**k, rise, h) for h in (0, 1))
        exact = H * 16 / np.hypot(16, rise)
        for a, b, sign in ((first, second, 1), (second, first, -1)):
            for factor in (0.99, 1.01):
                tol = factor * exact
                r = intersections(a, b, tolerance=tol, max_depth=0)
                if r.contacts:
                    (hit,) = r.contacts
                    gap = measured(hit, rise, sign)
                    errors.append(abs(hit.distance - gap))
                    xyz = np.subtract(hit.first.point, hit.second.point)
                    rounded.append(abs(np.hypot.reduce(xyz) - gap))
                    if factor < 1:
                        false_hits += 1
                    elif gap > tol:
                        invalid += 1
                    else:
                        passed += 1
                elif r.clear:
                    if factor < 1:
                        passed += 1
                    else:
                        false_clear += 1
                else:
                    undecided += 1
    print(
        f"2^{k:2}   correct {passed}/64   false hits {false_hits}   invalid sites {invalid}   false exclusions {false_clear}"
        f"   undecided {undecided}   distance error {max(errors, default=0):.6g}   XYZ error {max(rounded, default=0):.6g}"
    )
    if check:
        assert passed == 64 and len(errors) == 32
        assert max(errors) < 2e-17
    return k, max(errors, default=0), max(rounded, default=0)


def cases(offset, check):
    flat = panel(offset, [[[x, y, 0] for y in (0, 64)] for x in (0, 64)])
    bowl = panel(
        offset,
        [
            [[32 * i, 32 * j, 4 * (x + y) + 1] for j, y in enumerate([4, -2, 1])]
            for i, x in enumerate([1, -2, 4])
        ],
    )
    loop = panel(
        offset, [[[x, y, z] for y in (0, 16)] for x, z in zip([9, -3, -3, 9], [-9, 13, -13, 9])]
    )
    saddle = panel(
        offset, [[[64 * i, 64 * j, (3 * i - 1) * (3 * j - 2)] for j in (0, 1)] for i in (0, 1)]
    )
    circle = panel(
        offset,
        [
            [[32 * i, 32 * j, x + y - 1] for j, y in enumerate([4, -4, 4])]
            for i, x in enumerate([4, -4, 4])
        ],
    )
    print(f"Offset {offset:g}")
    for name, a, b, budget in (
        ("Separated", ramp(offset, 8, 0), ramp(offset, 8, -32), 16),
        ("Near miss", bowl, flat, 64),
        ("Self", loop, None, 512),
    ):
        r = intersections(a, b, tolerance=1e-12, max_pairs=budget, max_depth=3 if b is None else 5)
        print(
            f"{name}   pairs {r.pairs_checked}   unresolved {len(r.unresolved)}   truncated {r.truncated}   hits {len(r.contacts)}"
        )
        if check:
            assert not r.truncated and not r.unresolved
            if b is not None:
                assert r.clear
            else:
                assert r.contacts
                for c in r.contacts:
                    np.testing.assert_allclose(
                        sorted((c.first.uv[0], c.second.uv[0])), [0.25, 0.75], atol=2e-9, rtol=0
                    )

    r = singular_intersections(bowl, flat, tolerance=1e-12, max_pairs=64)
    print(f"Singular near miss   pairs {r.pairs_checked}   unresolved {len(r.unresolved)}")
    g = intersection_graph(
        saddle, flat, tolerance=1e-12, chord_tolerance=0.05 * H, max_depth=0, max_steps=80
    )
    print(f"Saddle   nodes {len(g.nodes)}   edges {len(g.edges)}   paths {len(g.paths())}")
    t = trace_intersections(
        circle, flat, tolerance=1e-12, chord_tolerance=0.04 * H, max_pairs=10, max_steps=140
    )
    print(f"Circle   arcs {len(t.curves)}   closed {sum(c.closed for c in t.curves)}")
    if check:
        assert not (r.points or r.regions or r.unresolved or r.truncated)
        assert not g.issues and len(g.nodes) == 5 and sorted(map(len, g.paths())) == [2, 2]
        assert not t.issues and len(t.curves) == 1 and t.curves[0].closed
        (span,) = t.curves[0].spans
        xy = 64 * (np.array([s.first.uv for s in span]) - 0.5)
        sag = 16 - np.linalg.norm((xy[:-1] + xy[1:]) / 2, axis=1)
        print(f"Circle   chords {len(sag)}   maximum sag {sag.max():.6g} spacings")
        assert sag.max() <= 0.04
    return circle, flat


def seam(offset):
    """Follow the circle into the separate world-space mesh assembly step."""
    a, b = cases(offset, True)
    graph = intersection_graph(a, b, tolerance=1e-12, chord_tolerance=0.5 * H)
    views = []
    for surface, side in ((a, "first"), (b, "second")):
        report = surface_regions(surface, graph, side=side)
        views.append(TrimmedSurface(surface, report, keep=report.locate(0.5, 0.5)))
    result = synchronize_trims(
        *views, gap_tolerance=0.002 * H, chord_tolerance=0.5 * H, max_depth=4, max_triangles=1000
    )
    if result.issues:
        assert offset >= 2.0**35 and result.issues[0].reason == "position_precision"
        print("Mesh assembly", result.issues[0])
    else:
        (span,) = result.seams[0].spans
        xy = np.array([s.first.uv for s in span])
        mid = (xy[:-1] + xy[1:]) / 2
        gap = abs(np.sum((4 * mid - 2) ** 2, axis=1) - 1) * H
        np.testing.assert_allclose(gap.max(), result.max_gap, atol=1e-16, rtol=0)
        print(
            f"Mesh assembly   reported gap {result.max_gap:.6g}   analytic midpoint gap {gap.max():.6g}"
        )


def interior():
    """Probe the separate tessellator with a half-spacing quadratic arch."""
    for offset in (0.0, 2.0**40):
        arch = panel(offset, [[[12 * i, y, z] for y in (0, 24)] for i, z in enumerate((0, 1, 0))])
        far = ramp(offset, 0, -4096)
        report = surface_regions(arch, intersection_graph(arch, far))
        mesh = TrimmedSurface(arch, report, keep=0).tessellate(chord_tolerance=H / 8, max_depth=0)
        assert mesh.truncated and mesh.reason == "depth_limit"
        np.testing.assert_allclose(mesh.max_error / H, 0.5, rtol=0, atol=1e-13)
        print(
            f"Arch {offset:g}  initial mesh error {mesh.max_error / H:g} spacings  analytic 0.5  truncated {mesh.truncated}"
        )


def figure(path, data):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    ink, teal, red = "#15344f", "#007974", "#bd4b23"
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.8, 4.8), width_ratios=(1, 1.13))
    fig.subplots_adjust(left=0.065, right=0.976, top=0.827, bottom=0.18, wspace=0.265)
    left.set_aspect("equal")
    left.set(
        xlim=(5.9, 10.1),
        ylim=(2.55, 5.45),
        xticks=range(6, 11),
        yticks=[3, 4, 5],
        xlabel="Local x in units of world spacing",
        ylabel="Local z",
    )
    x, y = np.meshgrid(range(6, 11), [3, 4, 5])
    left.scatter(x, y, s=23, color="#acc2cf", zorder=1)
    left.add_patch(
        Rectangle((7.5, 3.5), 1, 1, facecolor="#e3edf3", edgecolor="#8aa7b9", ls="--", zorder=0)
    )
    x = np.array([5.85, 10.15])
    for rise in (0, 1):
        left.plot(x, x * 7 / 16 + rise, color=teal, lw=2.3)
    half = np.array([7, -16]) * 8 / 305
    a, b = np.array([8, 4]) + np.outer([1, -1], half)
    left.plot(*zip(a, b), "o-", color=red, lw=2.7, ms=6, zorder=4)
    left.scatter([8], [4], s=59, color=ink, zorder=5, edgecolors="white")
    left.annotate(
        "Same rounded XYZ",
        (8, 4),
        xytext=(6.05, 4.83),
        fontsize=10.2,
        color=ink,
        arrowprops={"arrowstyle": "-", "color": ink, "shrinkB": 6},
    )
    left.annotate(
        "Gap = 0.916 spacings",
        a,
        xytext=(8.12, 2.86),
        ha="center",
        color=red,
        fontsize=10.2,
        arrowprops={"arrowstyle": "-", "color": red, "shrinkB": 6},
    )
    k, err, world = np.asarray(data).T
    right.set_yscale("log")
    right.plot(k, world, "o-", color=red, lw=2.1, ms=5, label="Subtracting rounded XYZ")
    right.plot(k, err, "o-", color=teal, lw=2.1, ms=5, label="Contact distance")
    right.set(
        xlim=(-1, 41),
        ylim=(5e-20, 1e-3),
        xlabel="Translation per axis in model units",
        ylabel="Largest absolute distance error",
    )
    right.set_yticks([1e-19, 1e-16, 1e-13, 1e-10, 1e-7, 1e-4])
    ticks = range(0, 41, 8)
    right.set_xticks(ticks, [rf"$2^{{{i}}}$" for i in ticks])
    right.grid(axis="y", color="#dbe4ec", lw=0.7)
    right.legend(frameon=False, loc="upper left", fontsize=10, labelcolor=ink)
    for ax, title in (
        (left, "Two tilted planes at a large offset"),
        (right, "Clearance checks at 13 translations"),
    ):
        ax.set_title(title, color=ink, pad=17, weight="bold", fontsize=14)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#a0b3be")
        ax.tick_params(colors=ink, length=3, labelsize=9.5)
        for axis in (ax.xaxis, ax.yaxis):
            axis.label.set_color(ink)
            axis.labelpad = 7
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--baseline", action="store_true", help="measure an older installation")
    parser.add_argument("--figure")
    args = parser.parse_args()
    if args.audit or args.baseline or args.figure:
        data = [sweep(k, not args.baseline) for k in (0, 8, 16, 20, *range(24, 41, 2))]
        if args.baseline:
            for shift in (0.0, 2.0**40):
                cases(shift, False)
        elif args.audit:
            for shift in (0.0, 2.0**30, 2.0**35, 2.0**40):
                seam(shift)
            interior()
        if args.figure:
            figure(args.figure, data)
    else:
        parser.print_help()
