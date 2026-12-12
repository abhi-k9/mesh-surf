"""Audit curvature continuity and plot the signed bend along a shared spoke."""

import argparse
from itertools import product

import numpy as np
from regular import audit, precision_check
from verify import base_extraction, cube, fan, shape_error

from mesh_surf import SplineMesh


def compare():
    grid = np.linspace(0, 0.5, 151)
    u, v = np.meshgrid(grid, grid)
    corners = []
    for rule in ("regular", "g2"):
        s = SplineMesh(*cube(), corner_rule=rule)
        corners.append(s.point(0, 0, 0))
        k = s.principal_curvatures(0, u, v, side="--")
        print(f"unit cube {rule}: sampled curvature range {k.min():.5g} to {k.max():.5g}")
    print(f"pole displacement {np.linalg.norm(corners[0] - corners[1]):.6g}")

    for name, (vertices, faces) in [("cube", cube())] + [(f"fan {n}", fan(n)) for n in (3, 5, 8)]:
        for rule in ("regular", "g2"):
            s = SplineMesh(
                vertices, faces, weights=np.linspace(0.7, 1.3, len(vertices)), corner_rule=rule
            )
            worst = shape_error(s)
            print(f"{name:6} {rule:7}: maximum operator jump {worst:.5g}")
            if rule == "g2":
                assert worst < 1e-9


def split(face, choice):
    if choice == 0:
        return [face]
    i = choice - 1
    a, b, c, d = face[i:] + face[:i]
    return [(a, b, c), (c, d, a)]


def topology_sweep():
    """All 3^6 choices of quad or diagonal on a cube, plus single-ring fans."""
    vertices, quads = cube()
    rng = np.random.default_rng(42)
    worst = 0.0
    for i, choices in enumerate(product(range(3), repeat=6)):
        faces = [part for quad, choice in zip(quads, choices) for part in split(quad, choice)]
        s = SplineMesh(
            vertices, faces, corner_rule="g2", weights=rng.uniform(0.7, 1.3, len(vertices))
        )
        # All eight cage controls must survive the initial refinement.
        gram = np.zeros((8, 8))
        for ids, matrix in s._cells.values():
            rows = matrix.reshape(-1, len(ids))
            gram[np.ix_(ids, ids)] += rows.T @ rows
        assert np.linalg.matrix_rank(gram) == 8
        if i % 36 == 0:
            _, err = base_extraction(s)
            worst = max(worst, err)
            for k in range(len(vertices)):
                s.insert_vertex_point(k)
            for j in range(len(faces)):
                s.insert_face_point(j)
            for a, b in s._base.endpoints:
                s.insert_edge_point(a, b)
                s.set_crease(a, b)
    print(f"729 cube layouts with full rank, 21 complete seam checks, largest residual {worst:.3g}")
    for n in range(3, 65):
        faces = [(0, i + 1, i + 1 + n, 1 + (i + 1) % n) for i in range(n)]
        s = SplineMesh(rng.normal(size=(1 + 2 * n, 3)), faces, corner_rule="g2")
        s.insert_vertex_point(0)
        s.insert_edge_point(0, 1)
        s.set_crease(0, 1)
    print("62 single-ring fans accepted vertex, edge and crease controls")


def plot(path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    ink = "#172f42"
    a, b = "#115b77", "#bd501a"
    cmap = LinearSegmentedColormap.from_list(
        "bend", ["#0b4b72", "#64abba", "#f5f5ec", "#f7b378", "#a53713"]
    )
    vertices, faces = fan(8)
    weights = np.linspace(0.7, 1.3, len(vertices))
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.7), gridspec_kw={"height_ratios": [1.32, 1]})
    fig.subplots_adjust(left=0.104, right=0.90, top=0.83, bottom=0.12, hspace=0.34, wspace=0.20)
    fig.text(0.055, 0.937, "Curvature across a shared edge", color=ink, weight="bold", fontsize=20)
    fig.text(
        0.055,
        0.892,
        "One weighted saddle cage with eight quads meeting at the center",
        color=ink,
        fontsize=12,
    )
    for col, (rule, label) in enumerate(
        (("regular", "G¹   /   quintic"), ("g2", "G²   /   degree nine"))
    ):
        s = SplineMesh(vertices, faces, weights=weights, corner_rule=rule)
        ax = axes[0, col]
        grid = np.linspace(0, 0.5, 95)
        u, v = np.meshgrid(grid, grid)
        for f in s._topology.vertex_faces[0]:
            p = s.point(f, u, v)
            mean = s.principal_curvatures(f, u, v, side="--").mean(axis=-1)
            levels = np.linspace(-0.8, 0.8, 101)
            m = ax.contourf(
                p[:, :, 0],
                p[:, :, 1],
                mean,
                levels=levels,
                cmap=cmap,
                extend="both",
                antialiased=False,
            )
        t = np.linspace(0, 0.5, 241)
        p = s.point(0, t, 0)
        ax.plot(p[:, 0], p[:, 1], "--", lw=1.7, color=ink)
        ax.scatter(*p[0, :2], s=28, zorder=4, color=ink)
        ax.set(xlim=(-0.84, 0.84), ylim=(-0.64, 0.64), aspect="equal")
        ax.set_title(label, fontsize=14, color=ink, weight="bold", pad=10)
        ax.axis("off")
        # Use a common unit tangent perpendicular to the edge. The charts
        # have different transverse partials even when the tangent plane agrees.
        direction = np.cross(s.normal(0, t, 0), s.derivatives(0, t, 0).du)
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        ax = axes[1, col]
        for op, color, style, name in (
            (s.shape_operator(0, t, 0, side="-+"), a, "-", "Face A"),
            (s.shape_operator(28, 0, t, side="+-"), b, "--", "Face B"),
        ):
            bend = np.einsum("ij,ijk,ik->i", direction, op, direction)
            ax.plot(2 * t, bend, color=color, lw=2.3, ls=style, label=name)
        ax.set(xlim=(0, 1), ylim=(-1.62, 1.75))
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(True, color="#dee5eb", lw=0.8)
        ax.tick_params(colors=ink, labelsize=9)
        ax.set_xlabel("Spoke parameter from center to midpoint", color=ink, fontsize=10)
        ax.legend(loc="upper left", frameon=False, ncol=2, fontsize=9)
        if col == 0:
            ax.set_ylabel("Transverse normal curvature", color=ink, fontsize=10)
        else:
            ax.text(0.5, -0.85, "The two curves coincide", color=ink, ha="center")
    cax = fig.add_axes([0.925, 0.54, 0.012, 0.255])
    colorbar = fig.colorbar(m, cax=cax, ticks=[-0.8, -0.4, 0, 0.4, 0.8])
    colorbar.set_label("Mean curvature", color=ink, fontsize=10)
    colorbar.ax.tick_params(labelsize=8)
    fig.text(
        0.065,
        0.033,
        "The dashed spoke in each map selects the edge below. Curvatures are in inverse model units.",
        color=ink,
        fontsize=10,
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topology", action="store_true")
    parser.add_argument("--precision", action="store_true")
    parser.add_argument("--figure")
    args = parser.parse_args()
    compare()
    audit("g2")
    if args.topology:
        topology_sweep()
    if args.precision:
        precision_check("g2")
    if args.figure:
        plot(args.figure)
