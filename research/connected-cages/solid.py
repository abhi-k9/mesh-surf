"""Check containment against solid angles, mesh volumes and thin walls."""

import argparse
from fractions import Fraction
from math import fsum
from statistics import median
from time import perf_counter

import numpy as np
from shell import torus

from mesh_surf import check_shell, classify_solid


def box(half_size, center=(0, 0, 0)):
    points = np.array([[x, y, z] for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)])
    sides = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [1, 3, 7, 5], [3, 2, 6, 7], [2, 0, 4, 6]]
    return points * half_size + center, np.array(sides)[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)


def tables(*parts):
    offsets = np.cumsum([0] + [len(x) for x, _ in parts[:-1]])
    return np.vstack([x for x, _ in parts]), np.vstack(
        [tri + k for k, (_, tri) in zip(offsets, parts, strict=True)]
    )


def checked(*parts):
    return check_shell(*tables(*parts))


def solid_angle(triangles, point):
    """Fraction of a sphere covered with orientation, using unit directions."""
    directions = triangles - point
    directions /= np.linalg.norm(directions, axis=2, keepdims=True)
    a, b, c = directions.transpose(1, 0, 2)
    numerator = (a * np.cross(b, c)).sum(axis=1)
    denominator = 1 + (a * b + b * c + c * a).sum(axis=1)
    return fsum(np.arctan2(numerator, denominator)) / (2 * np.pi)


def compare(report):
    """Compare every ordered pair using a different point on the child."""
    s = report.shell
    surfaces = [s.vertices[s.triangles[c.faces]] for c in s.components]
    residual = 0
    for i, tri in enumerate(surfaces):
        point = tri[-1].mean(axis=0)
        expected = set()
        for j, other in enumerate(surfaces):
            if i == j:
                continue
            w = solid_angle(other, point)
            assert min(abs(w), abs(w - 1)) < 1e-10, w
            residual = max(residual, abs(w - round(w)))
            if w > 0.5:
                expected.add(j)
        ancestors = set()
        parent = report.boundaries[i].parent
        while parent is not None:
            assert parent not in ancestors
            ancestors.add(parent)
            parent = report.boundaries[parent].parent
        assert expected == ancestors
    return residual


def transformed():
    rng = np.random.default_rng(1529)
    n = 16
    xyz, tri = tables(
        box(5),
        torus(n, n),
        box(0.25, (2, 0, 0)),
        box(0.125, (2, 0, 0)),
        box([0.25, 0.25, 0.625]),
        box(1, (8, 0, 0)),
    )
    volume = 1000 - (n * np.sin(2 * np.pi / n)) ** 2 + 0.5**3 - 0.25**3 - 0.5**2 * 1.25 + 8
    errors, residuals = [], []
    for trial in range(40):
        rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        transform = rotation @ [[(-1) ** trial, 0.25, 0], [0, 1.5, 0.375], [0, 0, 0.5]]
        scale = 2.0 ** int(rng.integers(-200, 201))
        points = (xyz @ transform + rng.uniform(-16, 16, 3)) * scale
        faces = rng.permutation(tri)
        reverse = rng.random(len(faces)) < 0.5
        faces[reverse] = faces[reverse, ::-1]
        r = classify_solid(check_shell(points, faces))
        assert r.valid, r.reason
        assert sorted(b.depth for b in r.boundaries) == [0, 0, 1, 1, 2, 3]
        assert len(r.bodies) == 3
        residuals.append(compare(r))
        errors.append(abs(r.volume / (0.75 * scale**3 * volume) - 1))
    assert max(errors) < 1e-12
    print("40 poses, 1200 ordered pairs, largest winding residual", max(residuals))
    print("Largest relative volume error", max(errors))


def audit():
    transformed()
    outer = 0.85
    inner = float(np.nextafter(outer, 0))
    r = classify_solid(checked(box(outer), box(inner)))
    reference = float(8 * (Fraction(outer) ** 3 - Fraction(inner) ** 3))
    assert r.valid and r.volume == reference
    naive = sum(b.signed_volume for b in r.boundaries)
    print(
        f"Thin wall  volume {r.volume:.12g}   rounded subtraction {naive:.12g}   error {abs(naive / reference - 1):.4%}"
    )
    for n in (24, 48, 96, 192):
        s = checked(torus(n, n), box(0.125, (2, 0, 0)), box(0.125))
        times = []
        for _ in range(3):
            start = perf_counter()
            r = classify_solid(s)
            times.append(1000 * (perf_counter() - start))
            assert r.valid and [b.parent for b in r.boundaries] == [None, 0, None]
            expected = (n * np.sin(2 * np.pi / n)) ** 2
            np.testing.assert_allclose(r.volume, expected, atol=0, rtol=1e-13)
        print(
            f"Torus   {len(s.triangles)} triangles   {r.intersections.pairs_checked} pairs   V={r.volume:.9f}   {median(times):.2f} ms"
        )
    for levels in (16, 64, 256):
        s = checked(*(box(i) for i in range(1, levels + 1)))
        start = perf_counter()
        r = classify_solid(s)
        elapsed = 1000 * (perf_counter() - start)
        assert r.valid and [b.depth for b in r.boundaries] == list(reversed(range(levels)))
        assert r.volume == sum((-1) ** i * (2 * i) ** 3 for i in range(1, levels + 1))
        print(f"{levels} levels   {len(r.bodies)} bodies   V={r.volume:g}   {elapsed:.2f} ms")


def sections(vertices, triangles, y=0.03125):
    """Intersect the example triangles with a plane avoiding their vertices."""
    points, edges = {}, {}
    for tri in triangles:
        ends = []
        for i, j in zip(tri, tri[[1, 2, 0]], strict=True):
            a, b = vertices[i], vertices[j]
            if (a[1] < y) == (b[1] < y):
                continue
            key = min(i, j), max(i, j)
            points[key] = (a + (b - a) * ((y - a[1]) / (b[1] - a[1])))[[0, 2]]
            ends.append(key)
        if ends:
            a, b = ends
            edges.setdefault(a, []).append(b)
            edges.setdefault(b, []).append(a)
    while edges:
        start = node = next(iter(edges))
        polygon = []
        while True:
            polygon.append(points[node])
            a, b = edges.pop(node)
            node = a if a in edges else b
            if node not in edges:
                assert start in (a, b)
                break
        yield np.array(polygon).T


def figure(path):
    import matplotlib.pyplot as plt

    ink, teal, blue, copper = "#133350", "#077d78", "#306499", "#ba4b21"
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12.5, 5.1), gridspec_kw={"width_ratios": [1, 1.65]}
    )
    fig.subplots_adjust(left=0.03, right=0.98, bottom=0.18, top=0.85, wspace=0.08)
    examples = [
        (
            left,
            "A body inside a cavity",
            "Two bodies   ·   Net volume 792",
            checked(box(5), box(3), box(1)),
            5.9,
            5.9,
        ),
        (
            right,
            "A body through a torus hole",
            "Two bodies   ·   One cavity in the tube",
            checked(torus(64, 48), box([0.32, 0.32, 1.45]), box(0.41, (2, 0, 0))),
            3.35,
            1.87,
        ),
    ]
    for ax, title, caption, shell, w, h in examples:
        r = classify_solid(shell)
        assert r.valid
        for boundary in sorted(r.boundaries, key=lambda b: b.depth):
            rows = shell.components[boundary.component].faces
            fill, edge = ("#98d8cf", teal) if boundary.component == 0 else ("#bfdbf3", blue)
            if boundary.cavity:
                fill, edge = "white", copper
            for x, z in sections(r.vertices, r.triangles[rows]):
                ax.fill(x, z, facecolor=fill, edgecolor=edge, linewidth=1.8)
        ax.set(aspect="equal", xlim=(-w, w), ylim=(-h, h))
        ax.set_axis_off()
        center = (ax.get_position().x0 + ax.get_position().x1) / 2
        fig.text(center, 0.91, title, ha="center", size=16, weight="bold", color=ink)
        fig.text(center, 0.083, caption, ha="center", size=12, color=ink)
    for x, z, text, color in [
        (0, 4, "Outer body", ink),
        (0, 2, "Void", copper),
        (0, 0, "Island", ink),
    ]:
        left.text(
            x,
            z,
            text,
            ha="center",
            va="center",
            size=10 if text == "Island" else 11,
            color=color,
            weight="bold",
        )
    for side in (-1, 1):
        for x, direction, color in [(5, 1, teal), (3, -1, copper), (1, 1, blue)]:
            left.annotate(
                "",
                xy=(side * (x + 0.85 * direction), 0),
                xytext=(side * x, 0),
                arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.8, "mutation_scale": 14},
            )
    for x, z, text, point in [
        (-2, 1.4, "Torus", (-2, 0.7)),
        (0.87, 1.64, "Separate body", (0, 1.1)),
        (2, -1.5, "Void", (2, -0.1)),
    ]:
        right.annotate(
            text,
            xy=point,
            xytext=(x, z),
            ha="center",
            va="center",
            size=11,
            color=ink,
            weight="bold",
            arrowprops={"arrowstyle": "-", "color": ink, "lw": 1.2},
        )
    fig.savefig(path, dpi=175, facecolor="white")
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
