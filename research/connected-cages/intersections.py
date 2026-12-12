"""Reproduce spatial bounds, candidate pruning and self-contact checks."""

import argparse
from collections import defaultdict
from itertools import combinations_with_replacement, product
from statistics import median
from time import perf_counter

import numpy as np
from diagnostics import exercise
from verify import cube, fan

from mesh_surf import SplineMesh, SplinePanel, intersections, spatial_bounds
from mesh_surf._intersect import _candidates, _Tree
from mesh_surf._spatial import roots


def loop():
    """X=(t², v/4, t(t²-1/16)) for t=u-1/2."""
    curve = zip((0.25, -1 / 12, -1 / 12, 0.25), (-3 / 32, 13 / 96, -13 / 96, 3 / 32))
    return SplinePanel([[[x, y, z] for y in (0, 0.25)] for x, z in curve], degree=(3, 1))


def plane(z):
    return SplinePanel([[[x, y, z] for y in (0, 1)] for x in (0, 1)], degree=1)


def check_candidates(first, second):
    """Compare median tree traversal with independent all-pairs enumeration."""
    same = first is second
    a, b = _Tree(list(first)), _Tree(list(second)) if not same else None

    def key(x, y):
        return tuple(sorted((id(x), id(y)))) if same else (id(x), id(y))

    for tol in (0.0, 0.02):
        all_pairs = combinations_with_replacement(first, 2) if same else product(first, second)
        expected = {
            key(p, q)
            for p, q in all_pairs
            if np.max(np.maximum(p.lower, q.lower) - np.minimum(p.upper, q.upper)) <= tol
        }
        found = [key(p, q) for p, q in _candidates(a, a if same else b, tol)]
        assert len(found) == len(expected) and set(found) == expected
    return len(first) * (len(first) + 1) // 2 if same else len(first) * len(second)


def check_boxes(surface, depth, rng):
    """Probe corners, edges, interiors and UV coverage of every sampled box."""
    grid = np.linspace(0, 1, 5)
    sites = np.stack(np.meshgrid(grid, grid), axis=-1).reshape(-1, 2)
    groups = defaultdict(list)
    for box in spatial_bounds(surface, depth=depth):
        groups[box.chart].append(box)
    n = 0
    for chart, boxes in groups.items():
        uv = np.array([p.bounds for p in boxes])
        spans = uv[:, 1::2] - uv[:, ::2]
        assert abs(np.prod(spans, axis=-1).sum() - 1) < 1e-12
        samples = np.vstack((sites, rng.random((15, 2))))
        u, v = (uv[:, None, ::2] + spans[:, None] * samples).transpose(2, 0, 1)
        p = surface.point(chart, u, v)
        lo = np.array([p.lower for p in boxes])[:, None]
        hi = np.array([p.upper for p in boxes])[:, None]
        assert np.all((p >= lo) & (p <= hi)), (chart, depth, np.max(np.maximum(lo - p, p - hi)))
        n += u.size
    return n


def witness_error(report, first, second):
    assert report.contacts and not report.truncated
    errors = []
    for contact in report.contacts:
        xyz = []
        for site, s in ((contact.first, first), (contact.second, second)):
            args = () if site.chart is None else (site.chart,)
            p = s.point(*args, *site.uv)
            np.testing.assert_allclose(p, site.point, rtol=0, atol=1e-14)
            xyz.append(p)
        errors.append(np.linalg.norm(xyz[0] - xyz[1]))
    assert max(errors) <= 1e-8
    return max(errors)


def audit():
    rng = np.random.default_rng(701)
    mixed = ([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0.7)], [(0, 1, 2, 3), (1, 4, 2)])
    sites, pairs = 0, 0
    for rule in ("cubic", "regular", "g2"):
        previous = None
        for name, data in (("cube", cube()), ("mixed", mixed), ("fan 5", fan(5))):
            s = SplineMesh(*data, corner_rule=rule)
            exercise(s, rng)
            count = sum(check_boxes(s, depth, rng) for depth in (0, 1))
            print(f"{rule} {name} enclosed {count} samples")
            sites += count
            pieces = list(roots(s))
            pairs += check_candidates(pieces, pieces)
            if previous:
                pairs += check_candidates(previous, pieces)
            previous = pieces
    print(f"{sites} positions and {pairs} exhaustive piece pairs at two tolerances")

    # Independent, guaranteed self-crossings under nonuniform affine maps.
    # Each map is nonsingular and keeps the two matching parameters.
    original = loop()
    points = np.array(list(original.control_points.values())).reshape(4, 2, 3)
    worst = 0.0
    for _ in range(12):
        rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        linear = np.diag(rng.uniform(0.75, 1.25, 3)) @ rot
        s = SplinePanel(points @ linear + rng.normal(size=3), degree=(3, 1))
        report = intersections(s, max_depth=3)
        worst = max(worst, witness_error(report, s, s))
    print(f"12 transformed crossings, largest witness residual {worst:.3g}")


def timed(label, query):
    r = query()
    times = []
    for _ in range(7):
        start = perf_counter()
        query()
        times.append(1000 * (perf_counter() - start))
    print(f"{label}: {median(times):.2f} ms")
    return r


def benchmark():
    s = loop()
    assert s.check_region().clear
    result = timed("cubic loop", lambda: intersections(s))
    assert not result.unresolved
    print(f"{len(result.contacts)} witnesses, max error {witness_error(result, s, s):.3g}")
    for hit in result.contacts:
        u = sorted((hit.first.uv[0], hit.second.uv[0]))
        np.testing.assert_allclose(u, [0.25, 0.75], atol=2e-7, rtol=0)

    m = SplineMesh(*cube(), corner_rule="g2", weights=np.linspace(0.7, 1.3, 8))
    for h in (
        m.insert_vertex_point(0),
        m.insert_edge_point(0, 1),
        m.insert_face_point(0),
        m.set_crease(0, 1),
    ):
        m.set_control_point(h, m.control_points[h] + [0, 0.01, 0.02])
        m.set_weight(h, 1.01)
    m.insert_segment(0, "u", 0.53125, 0.375, 0.625)
    boxes = spatial_bounds(m)
    r = timed("edited cube self query", lambda: intersections(m))
    print(f"{len(boxes)} boxes, {r.pairs_checked} pairs")
    assert r.clear

    p = plane(0.5)
    cut = timed("edited cube and plane", lambda: intersections(m, p))
    err = witness_error(cut, m, p)
    print(f"{len(cut.contacts)} witnesses, max error {err:.3g}, {len(cut.unresolved)} unresolved")
    far = plane(2)
    r = timed("edited cube and distant plane", lambda: intersections(m, far))
    assert r.clear and not r.pairs_checked

    u, v = np.meshgrid(np.linspace(0, 1, 31), np.linspace(0, 1, 31), indexing="ij")
    grid = SplinePanel(np.stack((u, v, u * v), axis=-1), degree=1)
    timed("900 panel cell boxes", lambda: spatial_bounds(grid))


def plot(path):
    """Draw the analytic crossing and the witnesses on the parameter domain."""
    import matplotlib.pyplot as plt

    s = loop()
    result = intersections(s)
    hit = result.contacts[0]
    x, _, z = hit.first.point
    ink = "#173040"
    blue, green, red = "#1767a0", "#187f70", "#c84921"
    fig, axes = plt.subplots(1, 2, figsize=(11.3, 5.95))
    fig.subplots_adjust(left=0.083, right=0.955, top=0.722, bottom=0.205, wspace=0.31)
    fig.text(
        0.055,
        0.902,
        "A regular sheet can still cross itself",
        fontsize=21,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.055,
        0.834,
        "One cubic-by-linear cell passes the local rank check. Two distinct parameter lines map to the same spatial line.",
        fontsize=11,
        color=ink,
    )
    a, b = axes
    a.set_title("Profile at fixed v", loc="left", color=ink, weight="bold", pad=13)
    b.set_title("Contacts in the parameter square", loc="left", color=ink, weight="bold", pad=13)
    for col, (l, r) in enumerate(((0.0, 0.5), (0.5, 1.0))):
        u = np.linspace(l, r, 301)
        p = s.point(u, 0.5)
        color = (blue, green)[col]
        label = ("First half", "Second half")[col]
        a.plot(p[:, 0], p[:, 2], lw=2.9, color=color, label=label)
        b.axvspan(l, r, color=color, alpha=0.07)
        b.axvline((l + r) / 2, color=color, lw=2)
    a.scatter([x], [z], s=64, c=red, edgecolors="white", zorder=5)
    a.annotate(
        "Same point",
        xy=(x + 0.002, z),
        xytext=(0.147, -0.007),
        color=red,
        fontsize=10,
        arrowprops={"arrowstyle": "->", "color": red},
    )
    a.set(xlim=(-0.01, 0.26), ylim=(-0.105, 0.105), xlabel="x", ylabel="z")
    a.legend(loc="upper left", frameon=False, fontsize=9)
    for contact in result.contacts:
        for site in (contact.first, contact.second):
            b.scatter(*site.uv, s=25, c=red, edgecolors="white", linewidth=0.6, zorder=5)
    b.set(xlim=(0, 1), ylim=(-0.025, 1.025), xticks=np.arange(5) / 4, xlabel="u", ylabel="v")
    b.annotate(
        "", xy=(0.73, 0.55), xytext=(0.27, 0.55), arrowprops={"arrowstyle": "<->", "color": ink}
    )
    b.text(0.5, 0.593, "Paired sites", ha="center", color=ink, fontsize=10)
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(True, color="#e3ebee", linewidth=0.9)
        ax.set_axisbelow(True)
        ax.tick_params(colors=ink, labelsize=9)
    fig.text(
        0.08,
        0.056,
        "Orange dots mark computed contacts. The two colored lines on the right show the exact solution at u = 0.25 and u = 0.75.",
        fontsize=10,
        color=ink,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--figure")
    args = parser.parse_args()
    if args.audit:
        audit()
    benchmark()
    if args.figure:
        plot(args.figure)
