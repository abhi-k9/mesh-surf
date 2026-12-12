"""Uniform interior design-basis probe for Wei et al. (2021), equations 4–22.

Only the one-ring of an isolated extraordinary vertex is extracted. An exterior
ring supplies its regular neighbors. The result maps the original cage controls
directly to 4 bicubic Bézier cells per face, with no multilevel editing state.
"""

from collections import defaultdict
from itertools import product

import numpy as np

CORNERS = ((0, 0), (1, 0), (1, 1), (0, 1))
INTERIOR = np.array(((1, 1), (2, 1), (2, 2), (1, 2)))
HALF = np.array(
    [[1, 0, 0, 0], [0.5, 0.5, 0, 0], [0.25, 0.5, 0.25, 0], [0.125, 0.375, 0.375, 0.125]]
)
SPLIT = (HALF, HALF[::-1, ::-1])


def vertex(sector, u, v, n):
    if u == v == 0:
        return ("center",)
    if v == 0:
        return ("spoke", sector, u)
    if u == 0:
        return ("spoke", (sector + 1) % n, v)
    return ("interior", sector, u, v)


def ring(n):
    return {
        (i, u, v): tuple(vertex(i, u + a, v + b, n) for a, b in CORNERS)
        for i, u, v in product(range(n), range(2), range(2))
    }


def join(faces, nets):
    """Average adjacent interior ordinates to set shared vertex and edge ordinates."""
    vertices, edges = defaultdict(list), defaultdict(list)
    for face, corners in faces.items():
        for i, a in enumerate(corners):
            b = corners[(i + 1) % 4]
            vertices[a].append((face, i))
            edges[frozenset((a, b))].append((face, i))
    boundary = {v for e, sides in edges.items() if len(sides) == 1 for v in e}
    for v, uses in vertices.items():
        if v not in boundary:
            mean = np.mean([nets[f][tuple(INTERIOR[i])] for f, i in uses], axis=0)
            for f, i in uses:
                nets[f][tuple(3 * np.array(CORNERS[i]))] = mean
    for endpoints, uses in edges.items():
        if len(uses) != 2:
            continue
        for v in endpoints:
            edge_points, near = [], []
            for f, i in uses:
                k = faces[f].index(v)
                near.append(nets[f][tuple(INTERIOR[k])])
                outward = INTERIOR[i] - INTERIOR[i - 1]
                edge_points.append((f, tuple(INTERIOR[k] + outward)))
            mean = np.mean(near, axis=0)
            for f, ij in edge_points:
                nets[f][ij] = mean


def extraction(n):
    faces = ring(n)
    labels = tuple(dict.fromkeys(k for face in faces.values() for k in face))
    unit = dict(zip(labels, np.eye(len(labels))))
    macro = {}
    for f, corners in faces.items():
        net = np.zeros((4, 4, len(labels)))
        for i, v in enumerate(corners):
            net[tuple(INTERIOR[i])] = (
                4 * unit[v]
                + 2 * unit[corners[i - 1]]
                + 2 * unit[corners[(i + 1) % 4]]
                + unit[corners[(i + 2) % 4]]
            ) / 9
        macro[f] = net
    join(faces, macro)
    cells = {
        (i, u, v): np.einsum("ai,bj,ijc->abc", SPLIT[u], SPLIT[v], macro[i, 0, 0])
        for i, u, v in faces
    }

    if n == 4:
        return labels, cells  # Regular bicubic control case for the transfer experiment.

    # Nonnegative circulant D-patch projection of the innermost interior ordinates.
    phi = 2 * np.pi / n
    psi = np.angle((1 + 0.4j * np.sin(phi)) * np.exp(-0.5j * phi))
    delta = np.subtract.outer(np.arange(n), np.arange(n)) * phi
    same = (1 + np.cos(delta)) / (2 * n)
    forward = (1 + np.cos(delta + 2 * psi)) / (2 * n)
    back = (1 + np.cos(delta - 2 * psi)) / (2 * n)
    a = np.array([cells[i, 0, 0][2, 1] for i in range(n)])
    b = np.array([cells[i, 0, 0][1, 2] for i in range(n)])
    center = (a + b).mean(axis=0) / 2
    for i in range(n):
        net = cells[i, 0, 0]
        net[1, 1] = center
        net[2, 1] = same[i] @ a + forward[i] @ b
        net[1, 2] = back[i] @ a + same[i] @ b
    join(faces, cells)
    return labels, cells


def verify(n):
    labels, cells = extraction(n)
    for e in cells.values():
        assert np.min(e) >= 0
        np.testing.assert_allclose(e.sum(axis=2), 1.0, rtol=0, atol=2e-15)
    for i in range(n):
        for half in (0, 1):
            left = cells[i, half, 0]
            right = cells[(i - 1) % n, 0, half]
            # Equality of Bernstein coefficients covers the whole shared edge and
            # every possible cage. The transverse coordinates point to opposite sides.
            np.testing.assert_allclose(left[:, 0], right[0, :], atol=2e-15, rtol=0)
            np.testing.assert_allclose(
                left[:, 1] - left[:, 0], right[0, :] - right[1, :], atol=2e-15, rtol=0
            )
        for j in (0, 1):
            a, b = cells[i, 0, j], cells[i, 1, j]
            np.testing.assert_allclose(a[3], b[0], atol=2e-15, rtol=0)
            np.testing.assert_allclose(a[3] - a[2], b[1] - b[0], atol=2e-15, rtol=0)
            a, b = cells[i, j, 0], cells[i, j, 1]
            np.testing.assert_allclose(a[:, 3], b[:, 0], atol=2e-15, rtol=0)
            np.testing.assert_allclose(a[:, 3] - a[:, 2], b[:, 1] - b[:, 0], atol=2e-15, rtol=0)

    theta = np.arange(n) * 2 * np.pi / n
    spoke = np.stack((np.cos(theta), np.sin(theta)), axis=1)
    xyz = []
    for label in labels:
        xy = np.zeros(2)
        if label[0] != "center":
            xy = label[2] * spoke[label[1]]
            if label[0] == "interior":
                xy = xy + label[3] * spoke[(label[1] + 1) % n]
        x, y = xy
        xyz.append((x, y, 0.1 * x * x + 0.15 * np.cos(x + 2 * y) + 0.1 * x * y + 0.2 * y))
    directions = []
    for i in range(n):
        e = cells[i, 0, 0]
        for ij in ((1, 0), (0, 1), (1, 1)):
            np.testing.assert_allclose(e[ij], e[0, 0], rtol=0, atol=2e-15)
        directions.extend([e[2, 0] - e[0, 0], e[0, 2] - e[0, 0]])
    singular = np.linalg.svd(directions, compute_uv=False)
    assert singular[1] > 1e-3 and singular[2] < 1e-14
    normals = []
    for i in range(n):
        net = cells[i, 0, 0] @ xyz
        np.testing.assert_allclose(net[1, 0], net[0, 0], atol=2e-15, rtol=0)
        np.testing.assert_allclose(net[0, 1], net[0, 0], atol=2e-15, rtol=0)
        # First derivatives vanish at the center. The two spoke curvature vectors
        # span the characteristic tangent plane on this nondegenerate test cage.
        normal = np.cross(net[2, 0] - net[0, 0], net[0, 2] - net[0, 0])
        assert normal[2] > 0
        normals.append(normal / np.linalg.norm(normal))
    error = np.max(np.linalg.norm(np.array(normals) - normals[0], axis=1))
    assert error < 1e-12
    print(
        f"valence {n}: {4 * n} cells, convex extraction, C1 spoke identities, "
        f"maximum unit-normal difference {error:.3g}"
    )


if __name__ == "__main__":
    for valence in (3, 5):
        verify(valence)
