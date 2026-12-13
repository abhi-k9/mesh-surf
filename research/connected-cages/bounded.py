"""Distance intervals and work limits for best-first trimmed projection."""

import argparse
from time import perf_counter

import numpy as np
from _ruled_reference import distance
from intersections import plane
from projection import CUBIC, QUINTIC, reference, wave

from mesh_surf import (
    SplinePanel,
    TrimmedSurface,
    intersection_graph,
    project_trimmed_bounded,
    surface_regions,
)


def competing():
    """Use the same 512 probes and power-basis reference as the local study."""
    work = []
    points = np.random.default_rng(37).uniform([0, 0, -0.5], [1, 1, 0.5], (512, 3))
    for name, spec in (("Cubic", CUBIC), ("Quintic", QUINTIC)):
        view, z = wave(*spec)
        truth = np.array([reference(z, p) for p in points])
        lower, upper = 0.0, np.inf
        for limit in (0, 8, 256):
            start = perf_counter()
            hit = project_trimmed_bounded(view, points, max_splits=limit)
            elapsed = perf_counter() - start
            assert (hit.lower_bound >= lower).all() and (hit.upper_bound <= upper).all()
            lower, upper = hit.lower_bound, hit.upper_bound
            assert (lower <= truth).all() and (truth <= upper).all()
            assert (hit.resolved == (hit.gap <= 1e-6)).all()
            assert (hit.splits[~hit.resolved] == limit).all()
            error = abs(hit.distance - truth)
            print(
                f"{name}  budget {limit}  resolved {hit.resolved.sum()}  local {hit.converged.sum()}  gap {hit.gap.max():.8g}  error {error.max():.8g}  splits {hit.splits.mean():.2f}/{hit.splits.max()}  time {elapsed:.3f} s"
            )
            if limit == 256:
                assert hit.resolved.all()
                work.append(hit.splits)
    return work


def cylinder_cases():
    """Return the nominal distances as well as the actual rounded inputs."""
    rng = np.random.default_rng(459)
    angles = rng.uniform(0, np.pi / 2, 24)
    radius = rng.uniform(0.05, 4, len(angles))
    radius[::6] = 0
    points = np.column_stack(
        (radius * np.cos(angles), radius * np.sin(angles), rng.uniform(-0.4, 3.4, len(angles)))
    )
    exact = np.hypot(radius - 2, np.maximum(0, abs(points[:, 2] - 1.5) - 1.5))
    controls = np.array([[[x, y, z] for z in (0, 3)] for x, y in ((2, 0), (2, 2), (0, 2))])
    for offset in (0.0, 1e3, 1e6):
        rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        move = np.array([offset, -offset, offset + 6.0])
        yield offset, controls @ rotation + move, points @ rotation + move, exact


def cylinders():
    """Check the represented sectors, including perturbations of the axis."""
    weights = [1, np.sqrt(0.5), 1]
    for offset, net, probes, exact in cylinder_cases():
        s = SplinePanel(
            net, weights=np.repeat(np.array(weights)[:, None], 2, axis=1), degree=(2, 1)
        )
        v = TrimmedSurface(
            s, surface_regions(s, intersection_graph(s, plane(-offset - 20))), keep=0
        )
        r = project_trimmed_bounded(v, probes, distance_tolerance=1e-8, max_splits=128)
        truth = np.array([float(distance(net, weights, p)) for p in probes])
        assert (r.lower_bound <= truth).all() and (r.upper_bound >= truth).all()
        assert r.resolved.all()
        # Check the input transformation against the analytic cylinder too.
        # Each control and probe rounds once on translation. A positive
        # rational average moves by at most the largest control displacement.
        assert abs(truth - exact).max() <= 2 * np.spacing(offset + 12) + 1e-14
        print(
            f"Cylinder {offset:g}  resolved {r.resolved.sum()}/{len(probes)}  gap {r.gap.max():.8g}"
            f"  nominal shift {abs(truth - exact).max():.8g}  distance error {abs(r.distance - truth).max():.8g}"
            f"  from rounded XYZ {abs(np.hypot.reduce(r.closest - probes, axis=-1) - truth).max():.8g}"
        )


def trace():
    view, z = wave(*CUBIC)
    point = np.array([0.96, 0.54, 0.38])
    truth = reference(z, point)
    for limit in (0, 1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 32):
        r = project_trimmed_bounded(view, point, distance_tolerance=1e-7, max_splits=limit)
        assert r.lower_bound <= truth <= r.upper_bound
        print(
            f"{r.splits:2}  [{r.lower_bound:.11f}, {r.upper_bound:.11f}]  gap {r.gap:.7g}  {r.reason}"
        )
        yield int(r.splits), float(r.lower_bound), float(r.upper_bound), float(r.gap)
        if r.resolved:
            break


def figure(path, steps, work):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogFormatterMathtext

    ink, teal, red = "#15344f", "#007974", "#bd4b23"
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.1, 4.6))
    fig.subplots_adjust(left=0.072, right=0.98, top=0.81, bottom=0.18, wspace=0.26)
    splits, _, _, gaps = np.asarray(steps).T
    left.set_yscale("log")
    left.plot(splits, gaps, "o-", color=teal, lw=2.2, ms=5)
    left.axhline(1e-7, color=red, lw=1.4, ls="--")
    left.text(0.4, 1.55e-7, "Requested gap", color=red, fontsize=10)
    left.annotate(
        "Closer point found",
        (3, gaps[3]),
        xytext=(5.4, 0.13),
        color=ink,
        fontsize=10.5,
        arrowprops={"arrowstyle": "-", "color": ink, "shrinkB": 6},
    )
    left.set(
        xlim=(-0.7, 22.7),
        ylim=(2.8e-8, 1.9),
        xticks=[0, 3, 6, 10, 14, 18, 22],
        xlabel="Cells split",
        ylabel="Remaining distance gap in model units",
    )
    left.set_yticks([1.0, 1e-2, 1e-4, 1e-6])
    left.yaxis.set_major_formatter(LogFormatterMathtext())
    bins = np.arange(0, 66, 5)
    for label, counts, color, shift in (
        ("Cubic", work[0], teal, -1.05),
        ("Quintic", work[1], red, 1.05),
    ):
        h, _ = np.histogram(counts, bins=bins)
        right.bar(bins[:-1] + 2.5 + shift, h, width=2, color=color, label=label)
    right.set(
        xlim=(0, 60),
        xticks=np.arange(0, 61, 10),
        xlabel="Cells split per query",
        ylabel="Queries per five-split interval",
    )
    right.legend(frameon=False, fontsize=10.5, labelcolor=ink)
    for ax, title in (
        (left, "Closing the gap on a cubic section"),
        (right, "Work to reach a $10^{-6}$ gap"),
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
        steps = list(trace())
        work = competing()
        if args.audit:
            cylinders()
        if args.figure:
            figure(args.figure, steps, work)
    else:
        parser.print_help()
