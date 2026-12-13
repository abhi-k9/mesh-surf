"""Test full-triangle bounds on analytic strips, a hole and edited controls."""

import argparse
from collections import Counter
from statistics import median
from time import perf_counter

import numpy as np
from sync import exact, wall
from tessellation_precision import OFFSETS, TOLERANCES, H, extrema, strip
from trim import bowl, detail, maximum

from mesh_surf import synchronize_trims


def sweep():
    totals = Counter()
    for offset in OFFSETS:
        stats = Counter()
        for rise in range(1, 33):
            face = strip(offset, (0, rise, 0))
            for target in TOLERANCES:
                options = {"chord_tolerance": target * H, "max_depth": 5}
                sampled = face.tessellate(**options)
                previous = extrema(sampled, offset, rise)[2].max()
                missed = not sampled.truncated and previous > target + 1e-11
                stats["sampled_misses"] += int(missed)
                m = face.tessellate(**options, bounded=True)
                peak = extrema(m, offset, rise)[2]
                assert np.all(peak * H <= m.error_bounds)
                assert m.max_error <= m.error_bound
                if m.truncated:
                    stats[m.reason] += 1
                    stats["within_target"] += int(peak.max() <= target + 1e-11)
                    assert m.error_bound > target * H
                else:
                    stats["passed"] += 1
                    assert m.error_bound <= target * H
                if missed:
                    print(
                        f"  rise {rise}  peak {previous:.7g}  target {target}  "
                        f"bounded {m.reason or 'pass'}  {len(m.triangles)} triangles"
                    )
        print(f"offset {offset:g}  {dict(stats)}")
        totals.update(stats)
    assert totals["sampled_misses"] == 5
    print("Total", dict(totals))


def polynomials():
    """Independent strip extrema from zeros of the derivative minus chord slope."""
    poly = np.polynomial.Polynomial
    x = poly([0, 1])
    for heights, f, tol in (
        ((0, 1, -1, 0), 3 * x * (1 - x) * (1 - 2 * x), 0.25),
        ((0, 1, -1.75, 1.75, -1, 0), 45 * poly.fromroots([0, 1 / 3, 1 / 2, 2 / 3, 1]), 0.05),
    ):
        face = strip(0, heights)
        results = []
        for bounded in (False, True):
            m = face.tessellate(chord_tolerance=tol * H, bounded=bounded)
            assert not m.truncated
            xyz = m.vertices[m.triangles] / H
            np.testing.assert_allclose(xyz[..., :2], 96 * m.uv, atol=1e-12, rtol=0)
            u, z = m.uv[..., 0], xyz[..., 2]
            true = np.zeros(len(u))
            for row, (sites, values) in enumerate(zip(u, z, strict=True)):
                for i in range(3):
                    a, b = sites[i - 1], sites[i]
                    p, q = values[i - 1], values[i]
                    if a == b:
                        assert abs(p - q) < 1e-12
                        continue
                    difference = f - (p + (x - a) * ((q - p) / (b - a)))
                    roots = difference.deriv().roots()
                    points = [
                        a,
                        b,
                        *(r.real for r in roots if np.isreal(r) and min(a, b) < r.real < max(a, b)),
                    ]
                    true[row] = max(true[row], abs(difference(np.array(points))).max())
            if bounded:
                assert np.all(true * H <= m.error_bounds)
                assert m.error_bound <= tol * H
            else:
                assert m.max_error / H <= tol < true.max()
            print(
                f"degree {f.degree()}  bounded {bounded}  {len(u)} triangles  "
                f"sampled {m.max_error / H:.6g}  actual {true.max():.6g}  "
                f"bound {m.error_bound / H if bounded else '-'}"
            )
            results.append(m)
        yield f, tol, results


def timings():
    for name, face, tol in (("hole", bowl(), 0.005), ("edit", detail(), 0.003)):
        for bounded in (False, True):
            times = []
            for _ in range(5):
                start = perf_counter()
                m = face.tessellate(chord_tolerance=tol, bounded=bounded)
                times.append(1000 * (perf_counter() - start))
            assert not m.truncated
            if name == "hole":
                peak = maximum(m.uv)
            else:
                rng = np.random.default_rng(250)
                w = rng.dirichlet([1.0, 1.0, 1.0], size=64)
                uv = w @ m.uv
                ideal = face.surface.point(0, *uv.transpose(2, 0, 1))
                peak = np.linalg.norm(ideal - w @ m.vertices[m.triangles], axis=2).max(axis=1)
            if bounded:
                assert np.all(peak <= m.error_bounds)
                assert m.error_bound <= tol
            print(
                f"{name}  bounded {bounded}  {len(m.triangles)} triangles  "
                f"check {peak.max():.7g}  bound {m.error_bound}  {median(times):.2f} ms"
            )


def seam():
    """Separate error over a retained triangle from the gap along a paired trace."""
    inputs, _ = wall(3)
    r = synchronize_trims(*inputs, chord_tolerance=0.02, gap_tolerance=0.004533, bounded=True)
    assert not r.issues
    assert max(r.first.error_bound, r.second.error_bound) <= 0.02
    x, gap = exact(r.seams[0].spans[0], 3)
    assert np.all(gap <= r.seams[0].gap_bounds) and r.gap_bound <= 0.004533
    print(f"Seam  {len(x) - 1} chords  sampled gap {r.max_gap:.10g}  continuous {gap.max():.10g}")


def figure(path, cases):
    import matplotlib.pyplot as plt

    f, tol, (_, mesh) = cases[1]
    ink, teal, red = "#15344f", "#007974", "#bd4b23"
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.4, 4.6))
    fig.subplots_adjust(left=0.075, right=0.978, bottom=0.17, top=0.8, wspace=0.27)
    u = np.linspace(0, 1, 801)
    sites = np.array([0, 1 / 3, 0.5, 2 / 3, 1])
    a.set_title("A feature hidden from every probe", loc="left", color=ink, weight="bold", pad=26)
    a.text(0, 1.045, "Degree-five strip, initial two triangles", transform=a.transAxes, color=ink)
    a.axhspan(-tol, tol, color=teal, alpha=0.08)
    for level in (-tol, tol):
        a.axhline(level, color=teal, lw=1.1, ls="--")
    a.plot(u, f(u), color=ink, lw=2.2)
    a.plot(sites, np.zeros(5), "o-", lw=1.6, color=red, ms=6)
    a.text(0.5, 0.07, "Sampled height  0", ha="center", color=red, weight="bold")
    a.text(0.5, -0.085, "Target band  ±0.05 h", ha="center", color=teal)
    a.text(0.19, 0.19, "Peak  0.214 h", color=ink, weight="bold")
    a.set(ylim=(-0.24, 0.24), ylabel="Height  /  h")
    b.set_title("Checking the entire triangle", loc="left", color=ink, weight="bold", pad=26)
    b.text(0, 1.045, "Lower boundary of the refined mesh, v = 0", transform=b.transAxes, color=ink)
    b.axhline(tol, color=red, ls="--", lw=1.5)
    b.text(0.5, 0.052, "Tolerance  0.05 h", ha="center", color=red)
    along = mesh.uv[..., 1] == 0
    rows = np.flatnonzero(along.sum(axis=1) == 2)
    for i in rows:
        ends = mesh.uv[i, along[i], 0]
        lo, hi = min(ends), max(ends)
        z = mesh.vertices[mesh.triangles[i, along[i]], 2] / H
        x = np.linspace(lo, hi, 101)
        chord = z[0] + (z[1] - z[0]) * (x - ends[0]) / (ends[1] - ends[0])
        height = mesh.error_bounds[i] / H
        b.fill_between([lo, hi], 0, height, color=teal, alpha=0.12, lw=0)
        b.plot(
            [lo, hi],
            [height] * 2,
            color=teal,
            lw=2.3,
            label="Triangle bound" if i == rows[0] else None,
        )
        b.plot(
            x,
            abs(f(x) - chord),
            color=ink,
            lw=1.8,
            label="Actual residual" if i == rows[0] else None,
        )
    b.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.855),
        labelcolor=ink,
        ncol=2,
        fontsize=9,
    )
    b.set(ylim=(-0.002, 0.058), ylabel="Absolute error  /  h")
    for ax in (a, b):
        ax.set(xlabel="Parameter u", xlim=(-0.02, 1.02))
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
        cases = list(polynomials())
        if args.audit:
            sweep()
            timings()
            seam()
        if args.figure:
            figure(args.figure, cases)
    else:
        parser.print_help()
