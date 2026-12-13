"""Independent integer separation tests and end-to-end shell interference checks."""

import argparse
from collections import Counter
from statistics import median
from time import perf_counter

import numpy as np
from intersections import plane
from isolation import circle, graph
from shell import torus
from sync import pair

from mesh_surf import (
    assemble_shell,
    check_shell,
    shell_intersections,
    synchronize_trims,
)


def reference(a, b):
    """Complete separating-axis test on small integers. No clipping or boxes."""
    u, v = np.roll(a, -1, axis=1) - a, np.roll(b, -1, axis=1) - b
    n, m = np.cross(u[:, 0], u[:, 1]), np.cross(v[:, 0], v[:, 1])
    # Both face normals and all nine pairs of edges. Include edge normals
    # in the face planes for the lower-dimensional, coplanar case.
    axes = np.concatenate(
        (
            n[:, None],
            m[:, None],
            np.cross(u[:, :, None], v[:, None, :]).reshape(len(a), 9, 3),
            np.cross(u, n[:, None]),
            np.cross(v, m[:, None]),
        ),
        axis=1,
    )
    x = np.einsum("ijk,ilk->ijl", axes, a)
    y = np.einsum("ijk,ilk->ijl", axes, b)
    gap = np.maximum(x.min(axis=2) - y.max(axis=2), y.min(axis=2) - x.max(axis=2))
    support = (gap == 0) & ((np.ptp(x, axis=2) > 0) | (np.ptp(y, axis=2) > 0))
    parallel = (np.cross(n, m) == 0).all(axis=1)
    labels = np.where(parallel, "overlap", "crossing")
    labels[support.any(axis=1)] = "touch"
    labels[(gap > 0).any(axis=1)] = ""
    return labels


def soup(rng, count, planar):
    xyz = rng.integers(-6, 7, size=(count * 2, 3, 3), dtype=np.int64)
    if planar:
        xyz[:, :, 2] = xyz[:, :, 0] - 2 * xyz[:, :, 1]
    a, b, c = xyz.transpose(1, 0, 2)
    xyz = xyz[np.cross(b - a, c - a).any(axis=1)][:count]
    assert len(xyz) == count
    return check_shell(xyz.reshape(-1, 3), np.arange(count * 3).reshape(-1, 3))


def compare(rng, planar):
    a, b = soup(rng, 97, planar), soup(rng, 83, planar)
    for other in (a, b):
        if a is other:
            x, y = np.triu_indices(len(a.triangles), 1)
        else:
            x, y = np.indices((len(a.triangles), len(other.triangles))).reshape(2, -1)
        p = a.vertices[a.triangles[x]].astype(np.int64)
        q = other.vertices[other.triangles[y]].astype(np.int64)
        oracle = reference(p, q)
        expected = {(i, j): label for i, j, label in zip(x, y, oracle, strict=True) if label}
        result = shell_intersections(a, other)
        assert not (result.unresolved or result.truncated)
        assert {hit.faces: hit.kind for hit in result.contacts} == expected
        assert len(result.contacts) == len(expected)
        print(
            "Planar" if planar else "Spatial",
            "self" if a is other else "two sets",
            len(x),
            "pairs",
            Counter(oracle.tolist()),
        )


def pyramid(tip):
    vertices = [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0], [0, 0, 2], tip]
    faces = [[i, (i + 1) % 4, j] for j in (4, 5) for i in range(4)]
    return check_shell(vertices, faces)


def audit():
    rng = np.random.default_rng(17982)
    compare(rng, False)
    compare(rng, True)
    for n in (12, 48, 96, 192):
        shell = check_shell(*torus(n, n))
        times = []
        for _ in range(3):
            start = perf_counter()
            r = shell_intersections(shell)
            times.append(1000 * (perf_counter() - start))
            assert shell.watertight and r.clear
        print(
            f"Torus  {len(shell.triangles)} triangles  {r.pairs_checked} pairs  {r.exact_pairs} exact  {median(times):.2f} ms"
        )

    center = (0.48, 0.53)
    views, _ = pair(graph(1.75 * circle(*center, 0.32)), plane(0), (center, center))
    for tol in (0.008, 0.002, 0.0005, 0.000125):
        result = synchronize_trims(*views, gap_tolerance=tol / 4, chord_tolerance=tol)
        shell = assemble_shell(result)
        r = shell_intersections(shell, max_pairs=8_000_000)
        assert shell.watertight and r.clear
        print(
            f"Cap  {tol:g}  {len(shell.triangles)} triangles  {r.pairs_checked} pairs  {r.exact_pairs} exact"
        )
    for tip, expected in (([0, 0, -1], 0), ([1.5, 0, 1], 3)):
        shell = pyramid(tip)
        r = shell_intersections(shell)
        assert shell.watertight and len(r.contacts) == expected and r.clear == (expected == 0)
        print("Tip", tip, "crossings", len(r.contacts))


def figure(path):
    import matplotlib.pyplot as plt

    ink, teal, blue, red = "#143350", "#087f78", "#4071ab", "#bc3542"
    base = [[-1.5, -1, 0], [1.8, -1, 0], [0, 1.9, 0]]
    cases = [
        (
            "Crossing",
            "Both interiors share a segment",
            base,
            [[-1.4, -0.22, -1.3], [1.35, 0.24, -1.3], [0.05, 0, 1.3]],
        ),
        (
            "Touch",
            "A vertex rests on the other face",
            base,
            [[0, 0, 0], [-1.25, -0.1, 1.5], [1.55, 0.05, 1.61]],
        ),
        (
            "Overlap",
            "The faces share an area",
            [[-1.55, -1, 0], [1.55, -1, 0], [0, 1.6, 0]],
            [[-1.55, 1, 0], [1.55, 1, 0], [0, -1.6, 0]],
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4))
    fig.subplots_adjust(left=0.015, right=0.985, bottom=0.16, top=0.84, wspace=0.08)
    for ax, (title, caption, a, b) in zip(axes, cases, strict=True):
        first, second = (check_shell(p, [[0, 1, 2]]) for p in (a, b))
        (hit,) = shell_intersections(first, second).contacts
        assert hit.kind == title.lower()

        def project(p, kind=hit.kind):
            x, y, z = np.asarray(p).T
            if kind == "overlap":
                return x, y
            return x + 0.42 * y, 0.6 * y + z - 0.16 * x

        layers = [(a, teal, "#94dad2")]
        if hit.kind == "crossing":
            left, right = sorted(hit.points)
            layers.insert(0, ([b[0], b[1], right, left], blue, "#9fbfe8"))
            layers.append(([left, right, b[2]], blue, "#9fbfe8"))
        else:
            layers.append((b, blue, "#9fbfe8"))
        for p, edge, color in layers:
            ax.fill(*project(p), facecolor=color + "99", edgecolor=edge, lw=1.8)
            ax.scatter(*project(p), s=22, color=edge, zorder=3)
        xy = project(hit.points)
        if hit.kind == "overlap":
            ax.fill(*xy, facecolor="#f6ada9", edgecolor=red, lw=2, zorder=4)
        elif hit.kind == "crossing":
            ax.plot(*xy, color=red, lw=4, solid_capstyle="round", zorder=4)
        ax.scatter(
            *xy,
            s=105 if hit.kind == "touch" else 40,
            color=red,
            edgecolors="white",
            linewidths=1.1,
            zorder=5,
        )
        ax.set(aspect="equal", xlim=(-2.1, 2.1), ylim=(-1.78, 1.85))
        ax.set_axis_off()
        x = (ax.get_position().x0 + ax.get_position().x1) / 2
        fig.text(x, 0.89, title, ha="center", size=16, weight="bold", color=ink)
        fig.text(x, 0.08, caption, ha="center", size=11.5, color=ink)
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--figure")
    args = parser.parse_args()
    if args.audit:
        audit()
    if args.figure:
        figure(args.figure)
    if not (args.audit or args.figure):
        parser.print_help()
