"""Reproduce graph topology, branch direction checks and close junctions."""

import argparse
from itertools import pairwise
from statistics import median
from time import perf_counter

import numpy as np
from intersections import plane
from isolation import circle, graph, line, product, square, transform

from mesh_surf import intersection_graph


def examples(stretch=1):
    u = square(0.5)[:, None]
    v = square(0.5)[None, :]
    yield "Saddle", graph(product(line(0.34), line(0.62).T)), 16, 5, [2, 2]
    yield (
        "Two junctions",
        graph(product(product(line(0.24), line(0.63)), line(0.39).T)),
        12,
        8,
        [2, 2, 3],
    )
    yield "Figure eight", graph(stretch**2 * product(u, u - 0.36**2) + v), 6, 1, [2]
    yield "Line and circle", graph(product(circle(0.5, 0.5, 0.32), line(0.39))), 4, 4, [2, 3]


def section(a, b, nodes, paths, **kw):
    g = intersection_graph(a, b, max_depth=6, **kw)
    assert not g.issues and not g.singular.truncated and not g.search.truncated
    assert not g.singular.unresolved and not g.search.unresolved
    assert len(g.nodes) == nodes and len(g.edges) == sum(paths)
    assert sorted(map(len, g.paths())) == paths
    assert sorted(end.edge for path in g.paths() for end in path) == list(range(len(g.edges)))
    for node in g.nodes:
        if node.kind == "branch":
            assert node.degree == 4 and len(node.continuations) == 2
        else:
            assert node.kind == "boundary" and node.degree == 1
    return g


def audit():
    rng = np.random.default_rng(674)
    floor = plane(0)
    errors = []
    for name, surface, count, nodes, paths in examples():
        times = []
        for _ in range(3):
            t = perf_counter()
            g = section(surface, floor, nodes, paths, max_step=0.08, chord_tolerance=0.0005)
            times.append(perf_counter() - t)
        uv = np.array([n.contact.first.uv for n in g.nodes if n.kind == "branch"])
        print(
            f"{name}  nodes={nodes}, edges={len(g.edges)}, paths={len(g.paths())}, {median(times) * 1000:.1f} ms"
        )
        for i in range(count):
            matrix = np.linalg.qr(rng.normal(size=(3, 3)))[0] @ np.diag(rng.uniform(0.7, 1.3, 3))
            shift = rng.uniform(-0.3, 0.3, 3)
            scale = (0, 0.045)[i % 2]
            inputs = [transform(s, matrix, shift, scale) for s in (surface, floor)]
            if i % 4 >= 2:
                inputs.reverse()
            g = section(*inputs, nodes, paths, max_step=0.08, chord_tolerance=0.0005)
            matches = [
                min(np.linalg.norm(uv - site.uv, axis=1))
                for n in g.nodes
                if n.kind == "branch"
                for site in (n.contact.first, n.contact.second)
            ]
            residual = max(q.distance for e in g.edges for span in e.spans for q in span)
            for path in g.paths():
                for left, right in pairwise(g.path_spans(path)):
                    p, q = left[-1], right[0]
                    for side in ("first", "second"):
                        assert (
                            np.linalg.norm(np.subtract(getattr(p, side).uv, getattr(q, side).uv))
                            < 1e-10
                        )
                    x = np.subtract(p.first.point, left[-2].first.point)
                    y = np.subtract(right[1].first.point, q.first.point)
                    assert x @ y > 0.85 * np.linalg.norm(x) * np.linalg.norm(y)
            errors.append((max(matches), residual))
    worst = np.max(errors, axis=0)
    assert worst[0] < 1e-10 and worst[1] < 1e-8
    print(len(errors), "transformed queries, maximum UV change and paired residual", worst)
    for gap, expected in ((0.003, 7), (0.0005, 6)):
        s = graph(product(product(line(0.5), line(0.5 + gap)), line(0.32).T))
        g = intersection_graph(s, floor, tolerance=1e-11)
        print(
            f"Gap {gap}  {len(g.edges)} edges, {len(g.issues)} issues, {len(g.singular.unresolved)} undecided pairs"
        )
        assert len(g.edges) == expected and len(g.issues) == 2 * (7 - expected)


def figure(path):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    ink, gold = "#15304c", "#ffb039"
    colors = ["#2866a5", "#087667", "#9a4a78"]
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.6))
    fig.subplots_adjust(left=0.04, right=0.97, top=0.82, bottom=0.23, wspace=0.22)
    cases = list(examples(stretch=4))
    for ax, (name, surface, _, nodes, paths) in zip(
        axes, (cases[1], cases[3], cases[2]), strict=True
    ):
        g = section(surface, plane(0), nodes, paths, chord_tolerance=0.00015)
        for color, route in zip(colors, g.paths()):
            xy = np.array([p.first.point[:2] for span in g.path_spans(route) for p in span])
            ax.plot(*xy.T, color=color, lw=2.5, solid_capstyle="round")
        for node in g.nodes:
            ax.scatter(
                *node.contact.first.point[:2],
                s=83 if node.kind == "branch" else 44,
                facecolor=gold if node.kind == "branch" else "white",
                edgecolor=ink,
                lw=1.4,
                clip_on=False,
                zorder=5,
            )
        ax.set(aspect="equal", xlim=(0, 1), ylim=(0, 1), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
        ax.tick_params(colors="#516178", labelsize=9, length=3)
        ax.spines[:].set_color("#a4b6c7")
        ax.set_title(name, pad=16, color=ink, fontsize=14, weight="bold")
        ax.set_facecolor("#f5f8fb")
        count = len(g.paths())
        ax.text(
            0.5,
            -0.18,
            f"{len(g.edges)} edges  ·  {count} {'paths' if count != 1 else 'path'}",
            ha="center",
            color=ink,
            transform=ax.transAxes,
            fontsize=11,
        )
    keys = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=8,
            markerfacecolor=c,
            markeredgecolor=ink,
            label=t,
        )
        for c, t in ((gold, "Junction"), ("white", "Boundary"))
    ]
    keys.append(Line2D([], [], lw=2.5, color=colors[0], label="One color per continuous path"))
    fig.legend(
        handles=keys,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.01),
        frameon=False,
        ncol=3,
        labelcolor=ink,
    )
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
