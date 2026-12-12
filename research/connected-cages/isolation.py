"""Discover multiple sections in a single pair of polynomial or rational cells."""

import argparse
from math import comb
from statistics import median
from time import perf_counter

import numpy as np
from intersections import plane

from mesh_surf import SplinePanel, intersections, trace_intersections


def square(center):
    return np.array([center**2, center**2 - center, (1 - center) ** 2])


def circle(x, y, r):
    return square(x)[:, None] + square(y)[None, :] - r * r


def line(x):
    return np.array([[-x, -x], [1 - x, 1 - x]])


def product(a, b):
    """Tensor Bernstein coefficients of the product of two scalar fields."""

    def factors(shape):
        m, n = (s - 1 for s in shape)
        return np.outer([comb(m, i) for i in range(m + 1)], [comb(n, j) for j in range(n + 1)])

    z = np.zeros(np.add(a.shape, b.shape) - 1)
    rows, cols = b.shape
    for (i, j), x in np.ndenumerate(a * factors(a.shape)):
        z[i : i + rows, j : j + cols] += x * b * factors(b.shape)
    return z / factors(z.shape)


def graph(z):
    u, v = np.mgrid[0 : 1 : complex(z.shape[0]), 0 : 1 : complex(z.shape[1])]
    return SplinePanel(np.stack([u, v, z], axis=2), degree=tuple(n - 1 for n in z.shape))


def examples():
    yield "Nested loops", graph(product(circle(0.44, 0.52, 0.32), circle(0.44, 0.52, 0.09)))
    yield "Line and loop", graph(product(line(0.5), circle(0.78, 0.44, 0.13)))
    yield "Reentry", graph(np.array([0, 1])[None, :] - square(0.41)[:, None] + 0.02)
    yield "Small loop", graph(product(circle(0.25, 0.41, 0.15), circle(0.805, 0.657, 0.011)))
    yield "Three lines", graph(product(line(0.19), product(line(0.5), line(0.81))))


def section(a, b, depth=8, **kw):
    r = trace_intersections(a, b, isolate=True, max_depth=depth, chord_tolerance=0.0005, **kw)
    assert not r.issues and not r.search.truncated
    assert not r.search.unresolved, (len(r.search.unresolved), r.search.pairs_checked)
    for c in r.curves:
        assert c.closed or c.start_reason == c.end_reason == "boundary"
    return r


def points(curve):
    return np.array([q.first.point for span in curve.spans for q in span])


def compare():
    p = plane(0)
    cases = []
    for (name, g), expected in zip(
        examples(), [(2, 2), (2, 1), (2, 0), (2, 2), (3, 0)], strict=True
    ):
        quick = trace_intersections(g, p, chord_tolerance=0.0005)
        full = section(g, p)
        assert len(quick.curves) == 1
        assert (len(full.curves), sum(c.closed for c in full.curves)) == expected
        print(
            f"{name}  {len(quick.curves)} -> {len(full.curves)} curves, "
            f"{full.search.pairs_checked} pairs, {len(full.search.contacts)} seeds"
        )
        cases.append((name, quick.curves[0], full.curves))
    return cases


def transform(s, matrix, shift, scale):
    # A nonsingular projective map of both inputs preserves their section
    # parameters. Its linear denominator produces nonuniform weights.
    xyz = np.array(list(s.control_points.values())).reshape(*(np.add(s.degree, 1)), 3)
    xyz = xyz @ matrix + shift
    weight = 1 + scale * (xyz @ [1, -0.4, 0.5])
    return SplinePanel(xyz / weight[..., None], weights=weight, degree=s.degree)


def audit():
    g = graph(product(circle(0.26, 0.29, 0.09), circle(0.74, 0.73, 0.13)))
    p = plane(0)
    rng = np.random.default_rng(424)
    transforms = [
        (np.linalg.qr(rng.normal(size=(3, 3)))[0], 0.3 * rng.normal(size=3), 0) for _ in range(8)
    ]
    transforms += [(np.array([[1, 0, 1], [0, 2, 0.4], [0.1, 0, 1]]), 0, k) for k in (0.03, 0.1)]
    errors = []
    for matrix, shift, scale in transforms:
        a, b = (transform(s, matrix, shift, scale) for s in (g, p))
        r = section(a, b)
        assert len(r.curves) == 2 and all(c.closed for c in r.curves)
        for curve, (x, y, radius) in zip(
            sorted(r.curves, key=lambda c: c.spans[0][0].first.uv[0]),
            [(0.26, 0.29, 0.09), (0.74, 0.73, 0.13)],
        ):
            uv = np.array([h.first.uv for s in curve.spans for h in s]) - [x, y]
            angle = np.unwrap(np.arctan2(uv[:, 1], uv[:, 0]))
            assert np.isclose(abs(angle[-1] - angle[0]), 2 * np.pi)
            errors.append(abs(np.linalg.norm(uv, axis=1) - radius).max())
    assert max(errors) < 1e-8
    print(f"8 rigid maps and 2 projective maps, maximum native radial error {max(errors):.3g}")

    for gap in np.geomspace(0.1, 2e-5, 8):
        roots = (0.5 - gap / 2, 0.5 + gap / 2)
        q = graph(product(line(roots[0]), line(roots[1])))
        r = section(q, p, depth=22, tolerance=1e-12, max_pairs=64)
        np.testing.assert_allclose(
            sorted(points(c)[0, 0] for c in r.curves), roots, atol=1e-10, rtol=0
        )
    print(f"8 close pairs, tightest spacing {gap:g} in {r.search.pairs_checked} box checks")

    # Add a shared quadratic height to both sheets. The cut still consists
    # of three distinct u values, now with curved instead of straight arcs.
    height = 0.1 * square(0.5)
    z = product(line(0.19), product(line(0.5), line(0.81)))
    a, b = graph(z + product(np.ones((4, 2)), height[None, :])), graph(np.tile(height, (2, 1)))
    r = section(a, b)
    np.testing.assert_allclose(sorted(points(c)[0, 0] for c in r.curves), [0.19, 0.5, 0.81])
    print(f"Two curved sheets, {len(r.curves)} arcs in {r.search.pairs_checked} box checks")

    for name, a in examples():
        medians = []
        for mode in (False, True):
            times = []
            for _ in range(5):
                t = perf_counter()
                intersections(a, p, isolate=mode, max_depth=8)
                times.append(1000 * (perf_counter() - t))
            medians.append(median(times))
        print(f"{name} search {medians[0]:.2f} ms, with isolation {medians[1]:.2f} ms")


def figure(path, cases):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ink, gray = "#173148", "#486075"
    blue, orange = "#1269aa", "#c8531e"
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.98))
    fig.subplots_adjust(left=0.055, right=0.975, bottom=0.10, top=0.72, wspace=0.25)
    fig.text(
        0.045,
        0.903,
        "Intersection curves missed by a single seed",
        fontsize=18,
        color=ink,
        weight="bold",
    )
    handles = [Line2D([0], [0], lw=3.3, color=c) for c in (blue, orange)]
    fig.legend(
        handles,
        ["First curve found", "Additional curve found with isolation"],
        ncol=2,
        frameon=False,
        labelcolor=gray,
        loc="upper left",
        bbox_to_anchor=(0.035, 0.879),
        fontsize=11,
    )
    for ax, (name, first, all_curves) in zip(axes, cases[:3], strict=True):
        # All curves lie in z=0. Match the fast mode by its first UV site.
        site = points(first)[0]
        nearest = min(all_curves, key=lambda c: np.linalg.norm(points(c) - site, axis=1).min())
        ax.set(aspect="equal", xlim=(0, 1), ylim=(0, 1), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
        ax.set_title(name, color=ink, fontsize=12.5, weight="bold", loc="left", pad=10)
        ax.grid(color="#dfE6ec")
        ax.tick_params(colors=gray, labelsize=9, length=0, pad=5)
        for spine in ax.spines.values():
            spine.set_color("#b9c8d3")
        for c in all_curves:
            x, y, _ = points(c).T
            color = blue if c is nearest else orange
            ax.plot(x, y, color=color, lw=3, zorder=4, solid_capstyle="round", clip_on=False)
            if not c.closed:
                ax.scatter(
                    x[[0, -1]],
                    y[[0, -1]],
                    color=color,
                    edgecolor="white",
                    s=45,
                    zorder=5,
                    clip_on=False,
                )
    fig.savefig(path, dpi=170, bbox_inches="tight", pad_inches=0.24)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--figure")
    args = parser.parse_args()
    cases = compare()
    if args.audit:
        audit()
    if args.figure:
        figure(args.figure, cases)
