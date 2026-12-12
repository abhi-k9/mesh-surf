"""Test quintic corner regularity, compare at equal model distances and plot reflection lines."""

import argparse
from functools import cache
from math import comb

import numpy as np
from curvature import check_fan, evaluate
from verify import cube, fan

from mesh_surf import SplineMesh
from mesh_surf._bezier import Derivatives, bernstein, tensor_field
from mesh_surf._curvature import principal_curvatures
from mesh_surf._fan import restrict


@cache
def factors(m, n):
    return np.outer([comb(m - 1, i) for i in range(m)], [comb(n - 1, j) for j in range(n)])


def product(a, b):
    """Bernstein product of scalar polynomials in two variables."""
    m, n = a.shape
    h, w = b.shape
    c = np.zeros((m + h - 1, n + w - 1))
    a = a * factors(m, n)
    b = b * factors(h, w)
    for i in range(m):
        for j in range(n):
            c[i : i + h, j : j + w] += a[i, j] * b
    return c / factors(*c.shape)


def determinant(net):
    """Numerator of projected oriented area. The denominator is W cubed."""
    p = len(net) - 1
    du = p * np.diff(net, axis=0)
    dv = p * np.diff(net, axis=1)
    return sum(
        product(net[:, :, i], product(du[:, :, j], dv[:, :, k]) - product(du[:, :, k], dv[:, :, j]))
        for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1))
    )


def lower_bound(coeff, depth=3):
    """A positive minimum certifies strict positivity in exact arithmetic."""
    if coeff.min() > 0 or depth == 0:
        return coeff.min()
    n = len(coeff)
    left = np.array([[comb(i, j) * 0.5**i for j in range(n)] for i in range(n)])
    pieces = left, left[::-1, ::-1]
    return min(lower_bound(restrict(coeff, a, b), depth - 1) for a in pieces for b in pieces)


def check_area(s):
    """Project each full sector onto its own oriented tangent plane at the pole."""
    bounds = []
    for key in s._regular:
        net = np.rot90(s._net(key)[0, 0], -key[1])
        x = net[1, 0, :3] - net[0, 0, :3] * net[1, 0, 3] / net[0, 0, 3]
        y = net[0, 1, :3] - net[0, 0, :3] * net[0, 1, 3] / net[0, 0, 3]
        x /= np.linalg.norm(x)
        y -= (x @ y) * x
        y /= np.linalg.norm(y)
        projected = np.stack((net[:, :, :3] @ x, net[:, :, :3] @ y, net[:, :, 3]), axis=2)
        bounds.append(lower_bound(determinant(projected)) / net[:, :, 3].max() ** 3)
    return min(bounds), len(bounds)


def audit(rule="regular"):
    rng = np.random.default_rng(918)
    count = 0
    for name, (v, f) in [("cube", cube()), ("weighted cube", cube())] + [
        (f"saddle {n}", fan(n)) for n in (3, 5, 6, 8, 12, 16, 32, 64)
    ]:
        weights = None if name == "cube" else rng.uniform(0.9, 1.1, len(v))
        s = SplineMesh(v, f, weights=weights, corner_rule=rule)
        bound, sectors = check_area(s)
        at_pole = np.array([s.principal_curvatures(i, 0, 0) for i in s._topology.vertex_faces[0]])
        spread = np.ptp(at_pole, axis=0).max()
        print(
            f"{name}: {sectors} sectors, min area bound {bound:.5g}, curvature spread {spread:.3g}"
        )
        assert bound > 0 and spread < 1e-9
        count += sectors
    print(f"total {count} regular sectors")


def models():
    base, cap, _ = check_fan(SplineMesh(*cube()))
    current = SplineMesh(*cube(), corner_rule="regular")
    return {"Cubic": base, "Degree-nine trial": cap, "Regular quintic": current._net((0, 0))[0, 0]}


def equal_distances(net, distances, slope):
    """Solve for chord distance from this surface's own pole along each ray."""
    p = len(net) - 1
    origin = net[0, 0, :3] / net[0, 0, 3]
    a = np.zeros_like(distances)
    b = np.ones_like(distances)
    for _ in range(52):
        u = (a + b) / 2
        h = tensor_field(bernstein(u, p), bernstein(slope * u, p), net)
        d = np.linalg.norm(h[:, :3] / h[:, 3:] - origin, axis=1)
        a = np.where(d < distances, u, a)
        b = np.where(d >= distances, u, b)
    np.testing.assert_allclose(d, distances, rtol=0, atol=1e-14)
    jet = Derivatives(*evaluate(net, u, slope * u))
    return np.abs(principal_curvatures(jet)).max(axis=-1)


def high_precision(net, u, v):
    """Independent high-precision quotient and curvature calculation on the stored net."""
    import mpmath as mp

    def polynomial(coeff, x, y):
        n, m = np.array(coeff).shape[:2]
        a = [comb(n - 1, i) * x**i * (1 - x) ** (n - 1 - i) for i in range(n)]
        b = [comb(m - 1, j) * y**j * (1 - y) ** (m - 1 - j) for j in range(m)]
        return mp.matrix(
            [
                mp.fsum(a[i] * b[j] * coeff[i, j, k] for i in range(n) for j in range(m))
                for k in range(4)
            ]
        )

    with mp.workdps(70):
        h = np.vectorize(mp.mpf, otypes=[object])(net)

        def partial(i, j):
            d = h
            for axis, count in enumerate((i, j)):
                for _ in range(count):
                    d = np.diff(d, axis=axis) * (d.shape[axis] - 1)
            return polynomial(d, mp.mpf(u), mp.mpf(v))

        p = partial(0, 0)
        du, dv = partial(1, 0), partial(0, 1)

        def project(x):
            return (x - p * (x[3] / p[3])) / p[3]

        a, b = project(du), project(dv)
        aa = project(partial(2, 0)) - a * (2 * du[3] / p[3])
        ab = project(partial(1, 1)) - (a * dv[3] + b * du[3]) / p[3]
        bb = project(partial(0, 2)) - b * (2 * dv[3] / p[3])
        normal = mp.matrix([a[i] * b[j] - a[j] * b[i] for i, j in ((1, 2), (2, 0), (0, 1))] + [0])
        normal /= mp.norm(normal)
        e, f, g = mp.fdot(a, a), mp.fdot(a, b), mp.fdot(b, b)
        l1, m, l2 = [mp.fdot(x, normal) for x in (aa, ab, bb)]
        area2 = e * g - f * f
        mean = (l1 * g + l2 * e - 2 * m * f) / (2 * area2)
        radius = mp.sqrt(max(0, mean**2 - (l1 * l2 - m * m) / area2))
        return np.array([float(mean - radius), float(mean + radius)])


def precision_check(rule="regular"):
    rng = np.random.default_rng(472)
    for name, (v, f) in (("cube", cube()), ("saddle 8", fan(8)), ("saddle 32", fan(32))):
        s = SplineMesh(v, f, weights=rng.uniform(0.8, 1.2, len(v)), corner_rule=rule)
        net = s._net((0, 0))[0, 0]
        errors = []
        for t in (0.0, 1e-30, 1e-14, 1e-8, 0.001, 0.25):
            for slope in (0.0, 0.37, 1.0):
                a = high_precision(net, t, slope * t)
                b = s.principal_curvatures(0, t / 2, slope * t / 2)
                errors.append(abs(a - b).max())
        print(f"{name} vs 70 digits: {max(errors):.3g}")
        assert max(errors) < 1e-9


def reflections(ax, net):
    """Orthographic reflection lines over the three congruent sectors of a cube corner."""
    v = np.ones(3) / np.sqrt(3)
    x = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
    y = np.cross(v, x)
    t = np.linspace(0, 1, 221)
    u, w = np.meshgrid(t, t)
    p, du, dv, *_ = evaluate(net, u.ravel(), w.ravel())
    n = np.cross(du, dv)
    if np.linalg.norm(n[0]) < 1e-14:
        n[0] = v
    n /= np.linalg.norm(n, axis=1)[:, None]
    r = 2 * (n @ v)[:, None] * n - v
    for sector in range(3):
        pos = np.roll(p, sector, axis=1)
        ray = np.roll(r, sector, axis=1)
        z = np.cos(22 * (ray @ (0.8 * x + 0.6 * y)))
        ax.contourf(
            (pos @ x).reshape(u.shape),
            (pos @ y).reshape(u.shape),
            z.reshape(u.shape),
            levels=[-1, 0, 1],
            colors=["#214359", "#dbecee"],
            antialiased=False,
        )
    ax.set_aspect("equal")
    ax.set(xlim=(-0.155, 0.155), ylim=(-0.155, 0.155))
    ax.axis("off")


def figure(path, cases):
    import matplotlib.pyplot as plt

    ink = "#162e42"
    colors = ["#9d4833", "#ad7217", "#006e6e"]
    fig = plt.figure(figsize=(11, 7.7))
    grid = fig.add_gridspec(
        2, 6, left=0.08, right=0.96, top=0.84, bottom=0.12, hspace=0.42, wspace=0.85
    )
    fig.text(
        0.05, 0.938, "Surface quality at a three-valent corner", size=19, color=ink, weight="bold"
    )
    fig.text(
        0.05,
        0.888,
        "Reflections on the same unit cube cage, viewed from the corner along its diagonal",
        size=11,
        color=ink,
    )
    for i, (name, net) in enumerate(cases.items()):
        ax = fig.add_subplot(grid[0, 2 * i : 2 * i + 2])
        reflections(ax, net)
        ax.set_title(name, color=colors[i], weight="bold", fontsize=12)
    distances = np.geomspace(1e-5, 0.13, 180)
    for i, title in enumerate(("Along a shared edge", "Along a face diagonal")):
        ax = fig.add_subplot(grid[1, 3 * i : 3 * i + 3])
        ax.set_title(title, loc="left", color=ink, weight="bold", fontsize=11)
        for (name, net), color in zip(cases.items(), colors):
            ax.loglog(
                distances, equal_distances(net, distances, i), lw=2.4, label=name, color=color
            )
        ax.set_xlim(distances[0], distances[-1])
        ax.set_xlabel("Chord distance from the corner", color=ink)
        ax.set_ylabel("Max. absolute curvature", color=ink)
        ax.grid(True, which="major", color="#dce5ee", linewidth=0.75)
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(colors=ink, labelsize=9)
        ax.legend(frameon=False, fontsize=9)
    fig.text(
        0.05,
        0.026,
        "Curvature is in inverse model units. The vertical scales differ between plots.",
        size=9,
        color=ink,
    )
    fig.savefig(path, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure")
    parser.add_argument("--precision", action="store_true")
    args = parser.parse_args()
    audit()
    cases = models()
    for name, net in cases.items():
        distances = np.array([1e-5, 1e-4, 1e-3, 0.01, 0.08])
        for slope in [0, 1]:
            print(name, slope, equal_distances(net, distances, slope))
    if args.precision:
        precision_check()
    if args.figure:
        figure(args.figure, cases)
