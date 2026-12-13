"""Reproduce UV area, chart connectivity and winding checks from sampled cuts."""

import argparse
from math import acos, pi, sqrt
from statistics import median
from time import perf_counter

import numpy as np
from graph import examples
from intersections import plane
from isolation import circle, graph, product, transform

from mesh_surf import SplineMesh, intersection_graph, surface_regions


def partition(a, b, count, *, chord=0.0005, **options):
    g = intersection_graph(a, b, chord_tolerance=chord, **options)
    start = perf_counter()
    result = surface_regions(a, g)
    elapsed = perf_counter() - start
    assert not result.issues, result.issues
    assert len(result.regions) == count
    return result, g, elapsed


def areas(result):
    return np.array(sorted(r.uv_area for r in result.regions))


def reference():
    yield sorted(x * y for x in (0.34, 0.66) for y in (0.62, 0.38))
    yield sorted(x * y for x in (0.24, 0.39, 0.37) for y in (0.39, 0.61))
    lobe = 2 * 0.36**3 / 3
    yield [lobe, lobe, 1 - 2 * lobe]
    d, r = 0.11, 0.32
    left = r * r * acos(d / r) - d * sqrt(r * r - d * d)
    right = pi * r * r - left
    yield sorted([left, right, 0.39 - left, 0.61 - right])


def transformed():
    rng = np.random.default_rng(281)
    floor = plane(0)
    errors = []
    for case, expected in zip(examples(), reference(), strict=True):
        name, surface, *_ = case
        times = []
        for i in range(6):
            rot = np.linalg.qr(rng.normal(size=(3, 3)))[0]
            matrix = rot @ np.diag(rng.uniform(0.85, 1.15, 3))
            shift = rng.uniform(-0.2, 0.2, 3)
            scale = 0.045 * (i % 2)
            a, b = [transform(s, matrix, shift, scale) for s in (surface, floor)]
            if i >= 3:
                a, b = b, a
            first, g, elapsed = partition(a, b, len(expected), max_depth=6)
            second = surface_regions(b, g, side="second")
            assert not second.issues
            times.append(elapsed * 1e3)
            x, y = areas(first), areas(second)
            errors.append((abs(sum(x) - 1), abs(x - y).max(), abs(x - expected).max()))
            for region in first.regions:
                assert region.outer.signed_uv_area > 0
                assert all(loop.signed_uv_area < 0 for loop in region.holes)
                signed = sum(loop.signed_uv_area for loop in region.loops)
                assert abs(signed - region.uv_area) < 1e-12
        print(name, f"median extraction {median(times):.2f} ms")
    worst = np.max(errors, axis=0)
    print(len(errors), "transforms, maximum errors in total area, agreement, exact area", worst)
    assert worst[0] < 1e-12 and worst[1] < 1e-8 and worst[2] < 0.002


def grid():
    return SplineMesh(
        [(u / 2, v / 2, 0) for v in range(3) for u in range(3)],
        [(i, i + 1, i + 4, i + 3) for i in (0, 1, 3, 4)],
    )


def charts(chord):
    a = grid()
    result, g, _ = partition(a, graph(circle(0.5, 0.5, 0.29)), 2, chord=chord)
    (i,) = result.locate(1, 1, chart=0)
    inner = result.regions[i]
    outer = result.regions[1 - i]
    assert len(outer.holes) == 1 and len(outer.holes[0].spans) == 4
    assert len(inner.pieces) == len(outer.pieces) == 4
    assert abs(inner.uv_area + outer.uv_area - 4) < 1e-12
    chords = sum(len(span) - 1 for edge in g.edges for span in edge.spans)
    error = abs(inner.uv_area / 4 - pi * 0.29**2)
    return result, chords, error


def audit():
    transformed()
    last = 1
    for tol in (0.002, 0.0005, 0.000125, 0.00003125):
        _, chords, error = charts(tol)
        print(
            f"Four charts, chord tolerance {tol:g}, {chords} chords, normalized area error {error:.4g}"
        )
        assert error < last and error < 2 * tol
        last = error


def figure(path):
    import matplotlib.pyplot as plt
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path

    def mapped(ring, chart):
        uv = np.asarray(ring)
        if chart is None:
            return uv
        return (uv + [chart % 2, chart // 2]) / 2

    p = plane(0)
    field = product(circle(0.44, 0.52, 0.32), circle(0.44, 0.52, 0.09))
    nested, _, _ = partition(p, graph(field), 3, chord=0.0001, isolate=True, max_depth=8)
    eight, _, _ = partition(p, list(examples(stretch=4))[2][1], 3, chord=0.00015, max_depth=6)
    four, _, _ = charts(0.00015)
    ink = "#15304c"
    sky, sea, amber = "#d3e5f6", "#83cec2", "#ffcd75"
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4))
    fig.subplots_adjust(left=0.04, right=0.97, top=0.82, bottom=0.16, wspace=0.22)
    cases = [
        (nested, "Nested circles", "3 regions  ·  2 holes"),
        (eight, "Figure eight", "3 regions  ·  2 holes"),
        (four, "One cut across four charts", "2 regions  ·  1 hole"),
    ]
    for ax, (result, title, caption) in zip(axes, cases, strict=True):
        for region, color in zip(
            sorted(result.regions, key=lambda r: -r.uv_area), (sky, sea, amber)
        ):
            for piece in region.pieces:
                poly = Path.make_compound_path(
                    *[
                        Path(mapped(ring, piece.chart), closed=True)
                        for ring in (piece.outer, *piece.holes)
                    ]
                )
                ax.add_patch(PathPatch(poly, facecolor=color, edgecolor=color, lw=0.5))
        if result is four:
            ax.axvline(0.5, color="#536e89", lw=1, ls=(0, (4, 3)))
            ax.axhline(0.5, color="#536e89", lw=1, ls=(0, (4, 3)))
        for region in result.regions:
            for loop in region.holes:
                for span in loop.spans:
                    ax.plot(*mapped(span.uv, span.chart).T, color=ink, lw=1.8)
        if result is eight:
            ax.scatter(0.5, 0.5, s=48, color="white", edgecolor=ink, lw=1.5, zorder=4)
        ax.set(aspect="equal", xlim=(0, 1), ylim=(0, 1), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
        ax.tick_params(colors="#516178", labelsize=9, length=3)
        ax.spines[:].set_color(ink)
        ax.set_title(title, pad=15, color=ink, fontsize=13, weight="bold")
        ax.text(0.5, -0.18, caption, ha="center", color=ink, transform=ax.transAxes, fontsize=11)
    fig.savefig(path, dpi=165, bbox_inches="tight", pad_inches=0.22)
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
