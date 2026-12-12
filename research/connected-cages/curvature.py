"""A higher degree corner experiment. Only the research script uses these masks."""

import argparse
from math import comb

import numpy as np
from verify import cube, fan

from mesh_surf import SplineMesh
from mesh_surf._bezier import bernstein, rational_jet, tensor_field
from mesh_surf._fan import restrict


def product(a, b):
    """Power coefficients of a product of two bivariate cubics."""
    result = np.zeros((7, 7))
    for i, j in np.argwhere(a):
        result[i : i + 4, j : j + 4] += a[i, j] * b
    return result


def lift(a):
    """Write a power polynomial in the degree-nine Bernstein basis."""
    m = np.array([[comb(i, j) / comb(9, j) for j in range(len(a))] for i in range(10)])
    return (m @ a @ m.T)[:, :, None]


def cap(net, pole, n):
    """Replace the low-order corner Taylor terms by a common quadratic cap.

    The first two rows on a spoke are changed together. The last three
    rows on each outer edge remain exactly the degree-elevated base.
    """
    elevate = np.array(
        [
            [comb(3, j) * comb(6, i - j) / comb(9, i) if 0 <= i - j <= 6 else 0 for j in range(4)]
            for i in range(10)
        ]
    )
    old = restrict(net, elevate, elevate)
    c = np.cos(2 * np.pi / n)
    x = np.zeros((4, 4))
    x[2, 0], x[3, 0], x[2, 1], x[1, 2] = 1, -0.25, -1.2 * c, 1.2
    y = x.T
    radius2 = product(x, x) + 2 * c * product(x, y) + product(y, y)
    center = net[0, 0]
    a, b = net[2, 0] - center, net[0, 2] - center
    tangent = center + 3 * (lift(x) * a + lift(y) * b)
    target = tangent + 0.5 * (1 + c) * lift(radius2) * (center - pole)
    i, j = np.indices((10, 10))
    use = (i <= 6) & (j <= 6) & (i + j <= 7)
    out = np.where(use[:, :, None], target, old)
    np.testing.assert_array_equal(out[7:], old[7:])
    np.testing.assert_array_equal(out[:, 7:], old[:, 7:])
    return out


def check_fan(s):
    """Test all spokes around vertex 0 on fixtures with quad faces."""
    vertex = 0
    faces = s._topology.vertex_faces[vertex]
    size = s._base.size
    pole = np.arange(size) == vertex
    incoming, outgoing = {}, {}
    for f in faces:
        face = s.faces[f]
        j = face.index(vertex)
        ids, matrix = s._cells[f, j]
        net = np.zeros((4, 4, size))
        net[:, :, ids] = np.rot90(matrix, -j)
        result = cap(net, pole, len(faces))
        assert result.min() >= 0
        np.testing.assert_allclose(result.sum(axis=2), 1, rtol=0, atol=3e-15)
        outgoing[face[(j + 1) % 4]] = result
        incoming[face[j - 1]] = result.transpose(1, 0, 2)
        if f == 0:
            reference, modified = net, result
    worst = 0
    for v, a in outgoing.items():
        b = incoming[v]
        worst = max(worst, abs(a[:, 0] - b[:, 0]).max(), abs(a[:, 1] + b[:, 1] - 2 * a[:, 0]).max())
    assert worst < 3e-15
    h = np.array([s._values[i] for i in range(size)])
    return reference @ h, modified @ h, worst


def evaluate(net, s, t):
    nets = {(0, 0): net}
    fields = {}
    for i, j in ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)):
        if i:
            nets[i, j] = np.diff(nets[i - 1, j], axis=0) * (len(net) - i)
        elif j:
            nets[i, j] = np.diff(nets[i, j - 1], axis=1) * (len(net) - j)
        a, b = nets[i, j].shape[:2]
        fields[i, j] = tensor_field(bernstein(s, a - 1), bernstein(t, b - 1), nets[i, j])
    return rational_jet(lambda i, j: fields[i, j], 2)


def curvature(net, s, t):
    """Maximum absolute principal curvature using the fundamental forms."""
    _, du, dv, duu, duv, dvv = evaluate(net, s, t)
    n = np.cross(du, dv)
    area = np.linalg.norm(n, axis=1)
    n /= area[:, None]

    def dot(a, b):
        return np.sum(a * b, axis=1)

    e, f, g = dot(du, du), dot(du, dv), dot(dv, dv)
    l_uu, m, l_vv = dot(duu, n), dot(duv, n), dot(dvv, n)
    mean = (e * l_vv + g * l_uu - 2 * f * m) / (2 * area**2)
    gauss = (l_uu * l_vv - m * m) / area**2
    return abs(mean) + np.sqrt(np.maximum(0, mean**2 - gauss))


def figure(path, t, samples):
    import matplotlib.pyplot as plt

    ink = "#162e42"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    fig.subplots_adjust(left=0.095, bottom=0.19, top=0.72, right=0.97, wspace=0.27)
    fig.text(0.046, 0.89, "Curvature near a three-valent corner", color=ink, size=17, weight="bold")
    fig.text(
        0.046,
        0.82,
        "Unit cube   /   maximum absolute principal curvature in inverse model units",
        color=ink,
        size=10,
    )
    for ax, name, (base, corrected) in zip(
        axes, ("Along a shared edge", "Along the face diagonal"), samples
    ):
        ax.set_title(name, loc="left", color=ink, fontsize=11, weight="bold")
        ax.loglog(t, base, color="#136d78", lw=2.3, label="Bicubic")
        ax.loglog(t, corrected, color="#bc4e29", lw=2.3, label="Trial cap")
        ax.set_xlabel("Distance parameter in the corner cell", color=ink, fontsize=9)
        ax.set_xlim(t[0], 1)
        ax.grid(True, which="major", color="#dfe6ec", lw=0.8)
        ax.tick_params(colors=ink, labelsize=9)
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#94a5b0")
        ax.legend(frameon=False, loc="upper right", fontsize=9)
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure")
    args = parser.parse_args()
    old, new, worst = check_fan(SplineMesh(*cube()))
    for n in (3, 5, 6, 7, 8, 12, 16, 32, 64):
        worst = max(worst, check_fan(SplineMesh(*fan(n)))[2])
    print(f"largest spoke coefficient mismatch {worst:.3g}")
    t = np.geomspace(0.002, 1, 501)
    samples = []
    for direction in (0, 1):
        before, after = [curvature(net, t, direction * t) for net in (old, new)]
        samples.append((before, after))
        print(
            f"t={direction}s: at s={t[0]} {before[0]:.4g} to {after[0]:.4g}, "
            f"cap maximum {after.max():.4g} at s={t[after.argmax()]:.4g}"
        )
    if args.figure:
        figure(args.figure, t, samples)
