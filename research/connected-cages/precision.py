"""Separate rounding of spline inputs, projection distances and returned XYZ."""

import argparse
from decimal import Decimal, localcontext

import numpy as np
from _ruled_reference import distance
from intersections import plane
from numpy.polynomial import Polynomial
from projection import CUBIC, reference

from mesh_surf import (
    SplinePanel,
    TrimmedSurface,
    intersection_graph,
    intersections,
    project_trimmed_bounded,
    surface_regions,
)


def project(net, weights, probes, goal, tolerance):
    w = np.repeat(np.array(weights)[:, None], 2, axis=1)
    s = SplinePanel(net, degree=(len(net) - 1, 1), weights=w)
    view = TrimmedSurface(s, surface_regions(s, intersection_graph(s, plane(-6))), keep=0)
    r = project_trimmed_bounded(view, probes, distance_tolerance=goal, tolerance=tolerance)
    truth = np.array([float(distance(net, weights, p)) for p in probes])
    assert r.resolved.all()
    assert (r.lower_bound <= truth).all() and (truth <= r.upper_bound).all()
    return r, truth


def address_floor(p, weight):
    """Best tangential accuracy from a binary64 u on the tilted plane."""
    with localcontext() as ctx:
        ctx.prec = 70
        width = Decimal(1) / 256
        x, _, z = map(Decimal.from_float, map(float, p))
        w = Decimal.from_float(weight)
        t = (4 * x + 2 * z) / (5 * width)
        u = float(t / (t + (1 - t) * w))

        def error(candidate):
            s = Decimal.from_float(float(candidate))
            return abs(s * w / (1 - s + s * w) - t) * width * Decimal(5).sqrt() / 2

        return float(min(map(error, [np.nextafter(u, 0), u, np.nextafter(u, 1)])))


def planes():
    """Test an exactly representable plane and queries, even at 2**40."""
    unit = 2.0**-12
    net = unit * np.array([[[x, y, x / 2] for y in (0, 16)] for x in (0, 16)])
    probes = unit * np.array([[5, 8, 3], [11, 7, 4], [6, 1, 5], [9, 14, 4]])
    exact = abs(2 * probes[:, 2] - probes[:, 0]) / np.sqrt(5)
    for w in (1e-6, 1e-3, 1, 1e3, 1e6):
        for offset in (0.0, 2.0**40):
            r, truth = project(net + offset, [1, w], probes + offset, 1e-12, 1e-14)
            np.testing.assert_allclose(truth, exact, rtol=5e-16)
            if not offset:
                baseline = r
            else:
                np.testing.assert_array_equal(r.distance, baseline.distance)
                np.testing.assert_array_equal(r.uv, baseline.uv)
                np.testing.assert_array_equal(r.closest[0], probes[0] + offset)
                assert r.lower_bound[0] > 0
        floor = np.array([address_floor(p, w) for p in probes])
        if w == 1e-6:
            np.testing.assert_allclose(r.residual, floor, rtol=5e-4)
            np.testing.assert_array_equal(r.converged, floor <= 1e-14)
        print(
            f"Plane  weight {w:g}  resolved {r.resolved.sum()}/4  stationary {r.converged.sum()}/4"
            f"  error {abs(r.distance - truth).max():.6g}  gap {r.gap.max():.6g}  splits {r.splits.max()}  address floor {floor.max():.6g}"
        )

    # Contrast the projection with the separate surface contact search.
    # The z ranges are disjoint by 24 units of world spacing.
    for offset in (0.0, 2.0**40):
        a = SplinePanel(net + offset, degree=1)
        b = SplinePanel(net + offset - [0, 0, 32 * unit], degree=1)
        search = intersections(a, b, max_pairs=16)
        assert search.clear and search.pairs_checked == 0
        print(
            f"Parallel planes  offset {offset:g}  clear {search.clear}  pairs {search.pairs_checked}"
            f"  truncated {search.truncated}  unresolved {len(search.unresolved)}"
        )


def cubics():
    """Track one set of 24 queries under increasing coordinate translations."""
    p = np.random.default_rng(37).uniform([0, 0, -0.5], [1, 1, 0.5], (24, 3))
    p[0] = (0.96, 0.54, 0.38)
    heights = [-1.02, 2.326666666666667, -2.326666666666667, 1.02]
    net = np.array([[[i / 3, y, z] for y in (0, 1)] for i, z in enumerate(heights)])
    weights = np.ones(4)
    original = np.array([float(distance(net, weights, q)) for q in p])
    zeros, scale = CUBIC
    curve = scale * Polynomial.fromroots(zeros)
    np.testing.assert_allclose(original, [reference(curve, q) for q in p], rtol=0, atol=1e-14)
    for k in range(0, 41, 8):
        move = np.array([1, -1, 1]) * 2.0**k
        probes = p + move
        r, truth = project(net + move, weights, probes, 1e-9, 1e-12)
        assert r.splits[0] > 0 and r.uv[0, 0] > 0.9
        input_shift = abs(truth - original).max()
        error = abs(r.distance - truth).max()
        world_error = abs(np.hypot.reduce(r.closest - probes, axis=1) - truth).max()
        assert error < 1e-13
        print(
            f"Cubic  2^{k}  input shift {input_shift:.6g}  error {error:.6g}  via XYZ {world_error:.6g}"
            f"  gap {r.gap.max():.6g}  splits {r.splits.max()}  stationary {r.converged.sum()}/24"
        )
        yield k, input_shift, error, world_error


def figure(path, samples):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    ink, teal, red = "#15344f", "#007974", "#bb4a21"
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.9, 4.95), width_ratios=(1.1, 1))
    fig.subplots_adjust(left=0.075, right=0.98, top=0.83, bottom=0.175, wspace=0.24)
    k, inputs, errors, xyz = np.asarray(samples).T
    left.set_yscale("log")
    left.plot(
        k,
        inputs,
        "o-",
        lw=2,
        ms=9,
        mfc="white",
        mew=1.6,
        color=ink,
        label="Shift in input geometry and queries",
    )
    left.plot(k, xyz, "s--", lw=1.3, ms=4, color=red, label="Error using world XYZ")
    left.plot(k, errors, "o-", lw=2.2, ms=5, color=teal, label="Error in returned distance")
    left.set(
        xlim=(-1, 41),
        ylim=(3e-17, 2e-3),
        ylabel="Largest distance change or error",
        xlabel="Translation per axis in model units",
    )
    left.set_xticks(k, [rf"$2^{{{int(i)}}}$" for i in k])
    left.set_yticks([1e-16, 1e-13, 1e-10, 1e-7, 1e-4])
    left.grid(axis="y", lw=0.65, color="#dbe4ec")
    left.legend(loc="upper left", frameon=False, fontsize=9.2, labelcolor=ink, handlelength=2.6)
    right.set_aspect("equal")
    right.set(
        xlim=(3.4, 6.65),
        ylim=(1.7, 4.05),
        xticks=[4, 5, 6],
        yticks=[2, 3, 4],
        xlabel="Local x in units of world spacing",
        ylabel="Local z",
    )
    right.add_patch(Rectangle((4.5, 2.5), 1, 1, facecolor="#eaf1f6", ec="#98aebf", ls="--"))
    x, y = np.meshgrid([4, 5, 6], [2, 3, 4])
    right.scatter(x, y, color="#8da5b7", s=24)
    right.plot([3.4, 6.65], [1.7, 3.325], color=teal, lw=2.4)
    right.plot([5, 5.2], [3, 2.6], color=red, lw=2.5)
    right.scatter([5], [3], color=ink, s=72, zorder=4)
    right.scatter([5.2], [2.6], color=red, s=65, zorder=4)
    right.text(3.62, 2.02, "Plane", rotation=26.565, color=teal, fontsize=11)
    right.text(5, 3.64, "Rounds to (5, 3)", ha="center", color=ink, fontsize=10.5)
    right.annotate(
        "Query",
        (5, 3),
        xytext=(4.12, 3.19),
        color=ink,
        fontsize=11,
        arrowprops={"arrowstyle": "-", "color": ink, "shrinkB": 7},
    )
    right.annotate(
        "Foot (5.2, 2.6)",
        (5.2, 2.6),
        xytext=(5.33, 2.17),
        color=red,
        fontsize=10.5,
        arrowprops={"arrowstyle": "-", "color": red, "shrinkB": 7},
    )
    for ax, title in (
        (left, "Cubic section at six translations"),
        (right, "A distance hidden by rounding"),
    ):
        ax.set_title(title, pad=17, color=ink, weight="bold", fontsize=14)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#a0b3be")
        ax.tick_params(colors=ink, length=3, labelsize=10)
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
        planes()
        samples = list(cubics())
        if args.figure:
            figure(args.figure, samples)
    else:
        parser.print_help()
