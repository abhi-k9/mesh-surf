"""Audit edited derivative enclosures and reproduce two local risk maps."""

import argparse
from collections import Counter
from statistics import median
from time import perf_counter

import numpy as np
from verify import cube, fan

from mesh_surf import SplineMesh
from mesh_surf._detail import _ORDERS, fields_for
from mesh_surf._fan import CORNERS
from mesh_surf._mesh_bounds import add_details, mesh_pieces
from mesh_surf._regions import _children, _hulls


def exercise(s, rng):
    """Stress overlapping edits, variable weights, nested detail and one-sided knots."""
    for v in range(s._base.size):
        s.insert_vertex_point(v)
    for _ in range(2):
        s.insert_vertex_point(0)
    for f in range(len(s.faces)):
        s.insert_face_point(f)
    for a, b in s._base.endpoints:
        s.insert_edge_point(a, b)
        if not s.is_creased(a, b):
            s.set_crease(a, b)
    s.insert_segment(0, "u", 0.53125, 0.375, 0.625, continuity=1)
    for k, p in s.control_points.items():
        s.set_control_point(k, p + rng.normal(0, 0.005, size=3))
        s.set_weight(k, rng.uniform(0.85, 1.15))


def verify_boxes(s, key, rng):
    """Compare the runtime evaluator against every homogeneous interval."""
    cells, nets, changes = mesh_pieces(s, key, _ORDERS)
    boxes = np.array(cells)
    area = ((boxes[:, 1] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 2])).sum()
    assert abs(area - 0.25) < 1e-14
    _chart, k = key
    corner = CORNERS[k]
    a, b = corner
    checked = 0
    for level in range(3):
        hull, anchor, frame = _hulls(nets)
        if changes:
            add_details(
                hull,
                boxes,
                anchor,
                frame,
                changes,
                corner,
                s._regular.get(key),
                s.corner_rule == "g2",
            )
        # Sample the open subcells to avoid side ambiguity at repeated knots.
        for _ in range(4):
            u, v = rng.uniform(boxes[:, ::2], boxes[:, 1::2]).T
            fields = fields_for(s._net(key), 2 * u - a, 2 * v - b, 2)
            s._add_details(key, fields, u, v, 2, "++")
            for ij, f in fields.items():
                local = f.copy()
                local[:, :3] = np.einsum("ij,ijk->ik", f[:, :3] - anchor * f[:, 3:], frame)
                bound = hull[ij]
                eps = 2e-10 * (1 + np.abs(local))
                assert np.all((local >= bound.lo - eps) & (local <= bound.hi + eps)), (
                    key,
                    ij,
                    level,
                )
            checked += len(u)
        if level < 2:
            boxes, nets = _children(boxes, nets)
    return checked


def audit():
    rng = np.random.default_rng(5433)
    mixed = ([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0.7)], [(0, 1, 2, 3), (1, 4, 2)])
    total = 0
    for name, data in (("cube", cube()), ("mixed", mixed), ("fan 5", fan(5))):
        for rule in ("cubic", "regular", "g2"):
            s = SplineMesh(*data, corner_rule=rule)
            exercise(s, rng)
            n = sum(verify_boxes(s, key, rng) for key in s._cells)
            print(f"{name} {rule} checked {n} jets")
            total += n
    print(f"{total} edited homogeneous jets checked")


def examples():
    plane = SplineMesh([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [(0, 1, 2, 3)])
    for _ in range(7):
        h = plane.insert_vertex_point(0)
    radius = 0.25 * 4**-6
    plane.set_control_point(h, plane.control_points[h] + [2 * radius, 0, 0])
    rounded = SplineMesh(*cube(), weights=np.linspace(0.7, 1.3, 8), corner_rule="g2")
    return plane, radius, rounded


def benchmark():
    plane, radius, s = examples()
    x, y = np.meshgrid(*[np.linspace(0, 1, 65)] * 2)
    ref = (0, 0, 1)
    assert np.all(plane.diagnostics(0, x, y, reference_normal=ref).alignment > 0)
    issue = plane.check_region(0, reference_normal=ref).issues[0]
    assert issue.reason == "orientation"
    print(f"detail radius {radius:.6g}, reversal at {tuple(map(float, issue.uv))}")
    u, v = np.random.default_rng(7).uniform(0, 1, (2, 10000))
    queries = [
        ("10k samples", lambda: s.diagnostics(0, u, v, offset=0.2)),
        ("regularity", lambda: s.check_region(0)),
        ("offset +0.1", lambda: s.check_region(0, offset=0.1)),
        ("offset +0.2", lambda: s.check_region(0, offset=0.2)),
    ]
    for label, query in queries:
        result = query()
        times = []
        for _ in range(7):
            start = perf_counter()
            query()
            times.append(1000 * (perf_counter() - start))
        print(f"{label} median {median(times):.2f} ms")
        if hasattr(result, "issues"):
            reasons = Counter(x.reason for x in result.issues)
            print(result.boxes_checked, "boxes", reasons)
            if label == "offset +0.2":
                assert reasons["offset"] > 0
            else:
                assert result.clear


def plot(path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    ink = "#132f45"
    cmap = LinearSegmentedColormap.from_list(
        "signed", ["#ad3622", "#f19d5b", "#fff6df", "#a1dbcf", "#095c70"]
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.3, 7.0))
    fig.subplots_adjust(left=0.075, right=0.968, wspace=0.24, top=0.78, bottom=0.245)
    fig.text(
        0.055, 0.923, "Where a local check finds trouble", weight="bold", color=ink, fontsize=20
    )
    fig.text(
        0.055,
        0.869,
        "Both maps show chart coordinates. The dark line marks zero. Orange indicates a reversal or a crossed limit.",
        color=ink,
        fontsize=11,
    )
    plane, radius, s = examples()
    grid = np.linspace(0, 1, 225)
    u, v = np.meshgrid(grid, grid)
    jet = plane.derivatives(0, radius * u, radius * v)
    jac = np.cross(jet.du, jet.dv)[..., 2]
    x, y = 0.30 * u, 0.70 + 0.30 * v
    margin = s.diagnostics(0, x, y, offset=0.2).offset_factors.min(axis=-1)
    for ax, (a, b, values, limits, title, caption, ticks) in zip(
        axes,
        [
            (
                u,
                v,
                jac,
                (-0.7, 1.0),
                "Fold after a small handle edit",
                "Signed projected area",
                [-0.6, -0.3, 0, 0.5, 1],
            ),
            (
                x,
                y,
                margin,
                (-0.16, 0.6),
                "Inward offset of 0.2 units",
                "Smaller offset factor",
                [-0.15, 0, 0.2, 0.4, 0.6],
            ),
        ],
    ):
        colors = TwoSlopeNorm(vmin=limits[0], vcenter=0.0, vmax=limits[1])
        im = ax.pcolormesh(a, b, values, shading="gouraud", norm=colors, cmap=cmap, rasterized=True)
        ax.contour(a, b, values, levels=[0], colors=ink, linewidths=1.35)
        ax.set_title(title, weight="bold", loc="left", pad=12, color=ink, fontsize=13)
        ax.set_aspect("equal")
        ax.tick_params(colors=ink, labelsize=9)
        ax.set_xlabel("u / radius" if ax == axes[0] else "u", color=ink)
        ax.set_ylabel("v / radius" if ax == axes[0] else "v", color=ink)
        xy = ax.get_position()
        bar = fig.add_axes([xy.x0, 0.132, xy.width, 0.016])
        fig.colorbar(im, cax=bar, orientation="horizontal", ticks=ticks)
        bar.tick_params(labelsize=9, colors=ink)
        bar.set_xlabel(caption, color=ink, fontsize=10)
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
