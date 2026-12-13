"""Check indexed trim topology and compare sampled error against an analytic maximum."""

import argparse
from statistics import median
from time import perf_counter

import numpy as np
from intersections import plane
from isolation import circle, graph
from regions import grid, partition

from mesh_surf import SplineMesh, TrimmedSurface


def aperture():
    s = grid()
    r, _, _ = partition(s, graph(circle(0.5, 0.5, 0.29)), 2, chord=0.002)
    return TrimmedSurface(s, r, keep=r.locate(0, 0, chart=0))


def bowl():
    s = graph(circle(0.47, 0.54, 0.26))
    r, _, _ = partition(s, plane(0), 2, chord=0.002)
    return TrimmedSurface(s, r, keep=r.locate(0, 0))


def detail():
    s = SplineMesh([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [(0, 1, 2, 3)])
    edit = s.insert_segment(0, "u", 0.39)
    weights = s.basis(0, 0.625, 0.5)
    handle = max(edit.created, key=lambda i: weights.get(i, 0))
    s.set_control_point(handle, s.control_points[handle] + [0, 0, 4])
    r, _, _ = partition(s, plane(-1), 1)
    return TrimmedSurface(s, r, keep=0)


def maximum(uv):
    """Exact largest vertical interpolation error per triangle for z = |uv-c|²-r²."""
    square = np.sum((uv - uv[:, [1, 2, 0]]) ** 2, axis=2)
    a, b, c = np.sort(square, axis=1).T
    x, y, z = uv.transpose(1, 2, 0)
    twice = (y[0] - x[0]) * (z[1] - x[1]) - (y[1] - x[1]) * (z[0] - x[0])
    assert (twice > 0).all()
    return np.where(c >= a + b, c / 4, a * b * c / (4 * twice**2))


def audit():
    face = aperture()
    m = face.tessellate()
    assert not m.truncated
    # All vertices in this flat case are on either the outer square or its hole.
    assert len(m.vertices) == len(m.triangles) == len(m.boundary_edges)
    xy = m.vertices[m.boundary_edges, :2]
    assert not np.isclose(xy, 0.5).all(axis=1).any()
    seam = np.flatnonzero(np.isclose(m.vertices[:, :2], 0.5).any(axis=1))
    assert len(seam) == 8
    assert all(len(set(m.charts[(m.triangles == i).any(axis=1)])) == 2 for i in seam)
    boundary_length = np.linalg.norm(xy[:, 1] - xy[:, 0], axis=1).sum()
    expected = sum(
        np.linalg.norm(np.diff(span.uv, axis=0), axis=1).sum() / 2
        for loop in face.regions[0].loops
        for span in loop.spans
    )
    assert abs(boundary_length - expected) < 1e-12
    print(f"Four charts, {len(m.vertices)} vertices, perimeter {boundary_length:.7f}")
    view = bowl()
    previous = np.inf
    for target in (0.02, 0.005, 0.00125, 0.0003125):
        timings = []
        for _ in range(5):
            start = perf_counter()
            m = view.tessellate(chord_tolerance=target)
            timings.append(1000 * (perf_counter() - start))
        true = maximum(m.uv).max()
        assert not m.truncated and m.max_error <= target
        assert m.max_error <= true + 1e-13 and true < previous
        assert true <= 4 * target / 3 + 1e-13
        assert view.contains(*m.uv.mean(axis=1).T).all()
        assert np.allclose(m.vertices[m.triangles], view.surface.point(*m.uv.transpose(2, 0, 1)))
        previous = true
        print(
            f"target {target:g}   {len(m.triangles)} triangles   sampled {m.max_error:.8g}   exact {true:.8g}   {median(timings):.2f} ms"
        )
    view = detail()
    coarse = view.tessellate(max_depth=0)
    uv = coarse.uv
    mids = (uv + uv[:, [1, 2, 0]]) / 2
    sites = np.concatenate((mids, uv.mean(axis=1, keepdims=True)), axis=1)
    assert not view.point(0, *sites.transpose(2, 0, 1))[..., 2].any()
    assert coarse.truncated and coarse.max_error > 0.2
    fine = view.tessellate()
    assert not fine.truncated and fine.vertices[:, 2].max() > 0.2
    print(
        f"Local edit, initial residual {coarse.max_error:.7g}, {len(fine.triangles)} triangles, final residual {fine.max_error:.7g}"
    )


def figure(path):
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.colors import LinearSegmentedColormap

    ink = "#15304c"
    colors = ["#cef0eb", "#75c9bf", "#368698", "#174466"]
    cmap = LinearSegmentedColormap.from_list("depth", colors)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    fig.subplots_adjust(left=0.035, right=0.975, top=0.82, bottom=0.18, wspace=0.18)
    m = aperture().tessellate()
    ax = axes[0]
    ax.add_collection(
        PolyCollection(
            m.vertices[m.triangles, :2],
            facecolor=np.array(colors)[m.charts],
            edgecolor=ink,
            lw=0.45,
        )
    )
    ax.add_collection(LineCollection(m.vertices[m.boundary_edges, :2], color=ink, lw=1.8))
    sites = m.vertices[np.isclose(m.vertices[:, :2], 0.5).any(axis=1), :2]
    ax.scatter(*sites.T, s=34, c="#ffb348", edgecolor=ink, zorder=4, clip_on=False)
    ax = axes[1]
    m = bowl().tessellate(chord_tolerance=0.015)
    z = m.vertices[m.triangles, 2].mean(axis=1)
    ax.add_collection(PolyCollection(m.uv, facecolor=cmap(z / z.max()), edgecolor=ink, lw=0.35))
    ax.add_collection(LineCollection(m.vertices[m.boundary_edges, :2], color=ink, lw=1.75))
    ax = axes[2]
    m = detail().tessellate(chord_tolerance=0.008)
    z = m.vertices[m.triangles, 2].mean(axis=1)
    ax.add_collection(PolyCollection(m.uv, facecolor=cmap(z / z.max()), edgecolor=ink, lw=0.4))
    for ax, title, caption in zip(
        axes,
        ["A hole across four charts", "Trimmed paraboloid", "Local control edit"],
        [
            "Gold points share vertex IDs",
            "Darker triangles sit higher",
            "Refinement follows the edit",
        ],
        strict=True,
    ):
        ax.set(aspect="equal", xlim=(0, 1), ylim=(0, 1), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
        ax.spines[:].set_color(ink)
        ax.tick_params(length=3, colors="#516178", labelsize=9)
        ax.set_title(title, pad=16, color=ink, fontsize=13, weight="bold")
        ax.text(0.5, -0.19, caption, ha="center", color=ink, transform=ax.transAxes, fontsize=11)
    fig.savefig(path, dpi=175, bbox_inches="tight", pad_inches=0.22)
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
