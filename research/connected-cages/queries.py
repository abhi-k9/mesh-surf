"""All-face reference projections, signed distances, trim UVs and timings."""

import argparse
from statistics import median
from time import perf_counter

import numpy as np
from intersections import plane
from isolation import circle, graph
from shell import torus
from solid import box, checked, solid_angle, tables
from sync import pair

from mesh_surf import (
    assemble_shell,
    check_shell,
    classify_solid,
    query_solid,
    synchronize_trims,
)


def bowl_cases():
    """Compare to exact exterior projections on a capped convex paraboloid."""
    center = np.array([0.48, 0.53])
    k, radius = 1.75, 0.32
    views, _ = pair(graph(k * circle(*center, radius)), plane(0), (center, center))
    # Points on an outward normal ray project back to its foot on a convex body.
    rng = np.random.default_rng(367)
    angles = rng.uniform(0, 2 * np.pi, 512)
    delta = 0.23 * np.sqrt(rng.random((512, 1))) * np.column_stack((np.cos(angles), np.sin(angles)))
    exact = np.column_stack((center + delta, k * ((delta**2).sum(axis=1) - radius**2)))
    normals = np.column_stack((2 * k * delta, -np.ones(len(delta))))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    queries = exact + 0.025 * normals
    for tol in (0.008, 0.004, 0.002, 0.001, 0.0005):
        result = synchronize_trims(*views, gap_tolerance=tol / 4, chord_tolerance=tol)
        solid = classify_solid(assemble_shell(result))
        r = query_solid(solid, queries)
        assert (r.location == "exterior").all() and (r.sources == 0).all()
        assert (r.charts == -1).all()
        yield tol, len(solid.triangles), result.views, queries, exact, r


def bowl_errors():
    for tol, size, views, _, exact, r in bowl_cases():
        spline = views[0].surface.point(*r.uv.T)
        error = abs(r.signed_distance - 0.025).max()
        gap = np.linalg.norm(spline - r.closest, axis=1).max()
        site = np.linalg.norm(spline - exact, axis=1).max()
        assert error < tol and gap < tol
        yield tol, size, error, gap, site


def dot(x, y):
    return np.sum(x * y, axis=-1)


def reference(triangles, point):
    """Visit every face. Compare the plane foot and clamped projections on all edges."""
    a, b, c = triangles.transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    foot = point - (dot(point - a, n) / dot(n, n))[:, None] * n
    inside = np.ones(len(a), bool)
    choices = []
    for x, y in ((a, b), (b, c), (c, a)):
        edge = y - x
        inside &= dot(np.cross(edge, foot - x), n) >= 0
        t = np.clip(dot(point - x, edge) / dot(edge, edge), 0, 1)
        choices.append(x + t[:, None] * edge)
    sites = np.concatenate([*choices, foot[inside]])
    distances = np.linalg.norm(sites - point, axis=1)
    i = np.argmin(distances)
    winding = solid_angle(triangles, point)
    depth = round(winding)
    assert abs(winding - depth) < 1e-9
    kind = "material" if depth % 2 else "void" if depth else "exterior"
    return sites[i], distances[i], kind


def compare():
    rng = np.random.default_rng(9421)
    xyz, faces = tables(torus(16, 12), box([0.25, 0.25, 1.5]), box(0.375, (2, 0, 0)))
    # Include a nearly central cluster in the cavity and another inside the post.
    queries = np.vstack(
        (
            rng.uniform(-3, 3, (128, 3)),
            rng.uniform(-0.3, 0.3, (32, 3)) + [2, 0, 0],
            rng.uniform(-0.2, 0.2, (32, 3)),
        )
    )
    worst = np.zeros(2)
    for trial in range(8):
        rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        transform = rotation @ np.array([[(-1) ** trial, 0.25, 0], [0, 1.5, 0.375], [0, 0, 0.5]])
        shift = rng.uniform(-5, 5, 3)
        s = classify_solid(check_shell(xyz @ transform + shift, rng.permutation(faces)))
        triangles = s.vertices[s.shell.triangles]
        inputs = queries @ transform + shift
        r = query_solid(s, inputs)
        assert set(r.location) == {"exterior", "material", "void"}
        for i, p in enumerate(inputs):
            site, d, kind = reference(triangles, p)
            assert r.location[i] == kind
            assert (r.signed_distance[i] < 0) == (kind == "material")
            errors = abs(d - abs(r.signed_distance[i])), np.linalg.norm(site - r.closest[i])
            worst = np.maximum(worst, errors)
    assert max(worst) < 1e-11
    print("1536 all-face comparisons, maximum distance and position errors", worst)


def audit():
    compare()
    for tol, n, error, gap, site in bowl_errors():
        print(
            f"Cap  {tol:g}   {n} triangles   distance {error:.10g}   UV gap {gap:.10g}   site {site:.10g}"
        )
    rng = np.random.default_rng(4276)
    p = rng.uniform(-3, 3, (3000, 3))
    for n in (12, 32, 96, 192):
        s = classify_solid(checked(torus(n, n)))
        elapsed = []
        for _ in range(3):
            start = perf_counter()
            r = query_solid(s, p)
            elapsed.append(perf_counter() - start)
        assert (r.barycentric >= 0).all()
        sites = np.einsum("ij,ijk->ik", r.barycentric, s.vertices[s.triangles[r.faces]])
        np.testing.assert_allclose(sites, r.closest, atol=1e-14, rtol=0)
        print(
            f"Torus  {len(s.triangles)} triangles   {1000 * median(elapsed):.2f} ms   {len(p) / median(elapsed):.0f} points/s"
        )


def figure(path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    ink, teal, red = "#15344f", "#007974", "#bd4b23"
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(13.4, 4.6), gridspec_kw={"width_ratios": [1.42, 1]}
    )
    fig.subplots_adjust(left=0.04, right=0.972, top=0.805, bottom=0.23, wspace=0.3)
    s = classify_solid(checked(torus(64, 32), box([0.34, 0.34, 1.45]), box(0.43, (2, 0, 0))))
    x, z = np.meshgrid(np.linspace(-3.5, 3.5, 253), np.linspace(-1.75, 1.75, 127))
    result = query_solid(s, np.stack((x, np.full_like(x, 0.04), z), axis=2))
    d = result.signed_distance
    cmap = LinearSegmentedColormap.from_list(
        "distance", [teal, "#90d5d0", "#f9fbf8", "#f9c892", "#d57139"]
    )
    levels = np.linspace(-1.0, 1.0, 61)
    image = left.contourf(x, z, d, levels=levels, cmap=cmap, extend="both")
    left.contour(
        x,
        z,
        d,
        levels=np.arange(-0.8, 1, 0.2),
        linewidths=0.45,
        colors=ink,
        alpha=0.25,
        linestyles="solid",
    )
    left.contour(x, z, d, levels=[0], linewidths=1.7, colors=ink)
    left.set(aspect="equal", xticks=[], yticks=[])
    left.spines[:].set_visible(False)
    for u, v, txt, color in [
        (-2, 0, "Material", "white"),
        (2, 0, "Void", ink),
        (-0.98, 1.21, "Exterior", ink),
    ]:
        left.text(u, v, txt, color=color, weight="bold", fontsize=10.5, ha="center", va="center")
    bar = fig.colorbar(
        image,
        cax=left.inset_axes([0.135, -0.185, 0.73, 0.045]),
        orientation="horizontal",
        ticks=[-1, -0.5, 0, 0.5, 1],
    )
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=ink, length=2, labelsize=9)
    bar.set_label("Signed distance in model units", color=ink, fontsize=10)
    tol, _, error, _, site = np.array(list(bowl_errors())).T
    right.set_xscale("log", base=2)
    right.set_yscale("log")
    right.plot(tol, site, "o-", color=red, lw=2, label="Position error at returned UV")
    right.plot(tol, error, "s-", color=teal, lw=2, label="Distance error")
    right.set_xticks(tol, [f"{t:g}" for t in tol])
    right.invert_xaxis()
    ticks = [0.0005, 0.001, 0.002, 0.005, 0.01]
    right.set_yticks(ticks, [f"{t:g}" for t in ticks])
    right.set_ylim(0.00026, 0.017)
    right.minorticks_off()
    right.tick_params(colors=ink, length=3, labelsize=9)
    right.grid(axis="y", lw=0.65, color="#dbe4ec")
    right.spines[["top", "right"]].set_visible(False)
    right.spines[["bottom", "left"]].set_color("#a0b3be")
    right.set_xlabel("Chord tolerance", color=ink, labelpad=8)
    right.set_ylabel("Maximum error in model units", color=ink, labelpad=7)
    right.legend(loc="lower left", fontsize=9.5, frameon=False, labelcolor=ink)
    for ax, title in (
        (left, "Signed distances in a torus section"),
        (right, "Closest points on a capped bowl"),
    ):
        center = (ax.get_position().x0 + ax.get_position().x1) / 2
        fig.text(center, 0.899, title, ha="center", size=15, color=ink, weight="bold")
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
