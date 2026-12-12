"""Reproduce isolated contact, crossing directions and positive-area overlap."""

import argparse
from statistics import median
from time import perf_counter

import numpy as np
from intersections import plane
from isolation import graph, square, transform
from tracing import cage

from mesh_surf import SplinePanel, singular_intersections


def graphs(x, y):
    yield "isolated", graph(square(x)[:, None] + square(y)[None, :])
    yield "branch", graph(np.outer(np.array([0, 1]) - x, np.array([0, 1]) - y))


def diamond():
    return SplinePanel(
        [[[0.5 + 0.75 * (i - j), -0.25 + 0.75 * (i + j), 0] for j in (0, 1)] for i in (0, 1)],
        degree=1,
    )


def solved(a, b):
    r = singular_intersections(a, b)
    assert not r.truncated and not r.unresolved, (r.pairs_checked, len(r.unresolved))
    return r


def transformed():
    # A common projective transformation preserves the two contact parameters.
    rng = np.random.default_rng(229)
    errors = []
    for scale in (0, 0.06):
        for _ in range(8):
            matrix = np.linalg.qr(rng.normal(size=(3, 3)))[0] @ np.diag(rng.uniform(0.8, 1.2, 3))
            shift = rng.uniform(-0.2, 0.2, 3)
            xy = rng.uniform(0.2, 0.8, 2)
            p = xy @ matrix[:2] + shift
            gradient = scale * np.array([1, -0.4, 0.5])
            w = 1 + p @ gradient
            expected = p / w
            # Differentiate P/w along the two exact section lines.
            lines = (matrix[:2] - np.outer(matrix[:2] @ gradient, expected)) / w
            lines /= np.linalg.norm(lines, axis=1, keepdims=True)
            floor = transform(plane(0), matrix, shift, scale)
            for kind, g in graphs(*xy):
                other = transform(g, matrix, shift, scale)
                for a, b in ((other, floor), (floor, other)):
                    r = solved(a, b)
                    (q,) = r.points
                    assert not r.regions and q.kind == kind
                    sites = q.contact.first, q.contact.second
                    uv = max(np.linalg.norm(s.uv - xy) for s in sites)
                    xyz = max(np.linalg.norm(s.point - expected) for s in sites)
                    angle = 0
                    if kind == "branch":
                        assert len(q.directions) == 2
                        angle = max(
                            min(np.linalg.norm(np.cross(d, v)) for d in q.directions) for v in lines
                        )
                    else:
                        assert not q.directions
                    errors.append((uv, xyz, q.normal_sine, angle))
    worst = np.max(errors, axis=0)
    print(len(errors), "queries, max errors (UV, XYZ, normal sine, line sine)", worst)
    assert worst.max() < 1e-11


def edited_cube():
    s = cage()
    h = s.insert_edge_point(0, 1)
    s.set_control_point(h, s.control_points[h] + [0, 0.03, 0])
    s.set_weight(h, 1.3)
    return s


def audit():
    transformed()
    a = plane(0)
    (polygon,) = solved(a, diamond()).regions
    x, y = np.array([hit.first.uv for hit in polygon.boundary]).T
    area = 0.5 * (x @ np.roll(y, -1) - y @ np.roll(x, -1))
    assert len(x) == 8 and abs(area - 7 / 8) < 1e-13
    print("Overlap area", area)
    r = solved(edited_cube(), edited_cube())
    assert len(r.regions) == 24 and not r.points
    print("Edited G² cube copies", len(r.regions), "regions")
    for name, other in [*graphs(0.287, 0.621), ("affine overlap", diamond())]:
        times = []
        for _ in range(7):
            t = perf_counter()
            r = solved(other, a)
            times.append(perf_counter() - t)
        print(f"{name}  {r.pairs_checked} pairs, {median(times) * 1e3:.2f} ms")


def figure(path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Polygon

    ink, blue, teal, gold = "#15304c", "#3166a8", "#087667", "#ffb039"
    x, y = 0.39, 0.56
    u, v = np.mgrid[0:1:201j, 0:1:201j]
    floor, other = plane(0), diamond()
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.1))
    fig.subplots_adjust(left=0.04, right=0.97, top=0.80, bottom=0.15, wspace=0.22)
    palette = LinearSegmentedColormap.from_list("height", ["#a7d4ca", "#f8f9f6", "#95bce4"])
    examples = zip(axes[:2], graphs(x, y), ("Isolated touch", "Crossing branches"), strict=True)
    for ax, (kind, g), name in examples:
        (q,) = solved(g, floor).points
        assert q.kind == kind
        p = np.array(q.contact.first.uv)
        z = g.point(u, v)[..., 2]
        limit = np.abs(z).max()
        ax.contourf(u, v, z, levels=np.linspace(-limit, limit, 41), cmap=palette)
        ax.contour(
            u,
            v,
            z,
            levels=np.linspace(-limit, limit, 17),
            colors=ink,
            alpha=0.35,
            linewidths=0.65,
            linestyles="solid",
        )
        for line in q.directions:
            ax.plot(*(p[:, None] + np.outer(line[:2], [-2, 2])), color=ink, lw=2)
        ax.scatter(*p, s=88, facecolor=gold, edgecolor=ink, zorder=3, lw=1.6)
        ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
        ax.set_title(name, pad=16, color=ink, fontsize=14, weight="bold")
    ax = axes[2]
    (region,) = solved(floor, other).regions
    xy = np.array([q.first.point[:2] for q in region.boundary])
    ax.add_patch(Polygon(xy, facecolor="#b5e0d7", edgecolor="none"))
    for surface, color in ((floor, blue), (other, teal)):
        corners = [surface.point(i, j)[:2] for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))]
        ax.add_patch(Polygon(corners, fill=False, edgecolor=color, lw=1.8, clip_on=False))
    ax.scatter(*xy.T, s=45, facecolor=gold, edgecolor=ink, lw=1.2, zorder=3)
    ax.text(0.5, 0.5, "7/8", color=ink, ha="center", va="center", weight="bold", fontsize=16)
    ax.set(xlim=(-0.25, 1.25), ylim=(-0.25, 1.25), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
    ax.set_title("Shared area", pad=16, color=ink, fontsize=14, weight="bold")

    for ax, caption in zip(
        axes, ("One contact point", "Two tangent lines", "Eight paired vertices"), strict=True
    ):
        ax.set_aspect("equal")
        ax.tick_params(colors="#516178", labelsize=9, length=3)
        ax.spines[:].set_color("#a4b6c7")
        ax.text(0.5, -0.18, caption, ha="center", color=ink, transform=ax.transAxes, fontsize=11)
    fig.savefig(path, dpi=165, bbox_inches="tight", pad_inches=0.25)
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
