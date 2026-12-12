"""Coefficient-level seam tests and numerical control checks for connected spline meshes."""

import argparse
from functools import partial
from math import comb
from statistics import median
from time import perf_counter

import numpy as np

from mesh_surf import SplineMesh
from mesh_surf._chart import ChartBasis
from mesh_surf._corner import elevation
from mesh_surf._detail import _PROFILE
from mesh_surf._fan import CORNERS, restrict


def check_transfer():
    """Compare every polynomial coefficient of the two center profiles."""
    lr = ChartBasis.initial()
    assert len(lr.scales) == 25
    spans = np.vstack((_PROFILE[::-1, ::-1], _PROFILE))
    errors = []
    for i, cell in enumerate(lr.layout.mesh.cells):
        active = [k in lr.scales for k in lr.layout.support[i]]
        coeff = lr.layout.matrix(i)[active].sum(axis=0).reshape(4, 4)
        x, y = (round(16 * a - 4) for a in (cell.u0, cell.v0))
        errors.append(abs(coeff - np.outer(spans[x], spans[y])).max())
    assert len(errors) == 64 and max(errors) < 2e-15
    print(f"face to LR: {16 * len(errors)} coefficients, max error {max(errors):.3g}")


def cube():
    vertices = [
        (0, 0, 0),
        (1, 0, 0),
        (1, 1, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (1, 1, 1),
        (0, 1, 1),
    ]
    faces = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (3, 2, 6, 7), (1, 5, 6, 2), (0, 3, 7, 4)]
    return vertices, faces


def fan(n):
    # A second ring reaches regular charts and the open boundary.
    vertex_ids = {}
    vertices, faces = [], []
    angle = 2 * np.pi * np.arange(n) / n
    spoke = np.column_stack((np.cos(angle), np.sin(angle)))
    for i in range(n):
        for a in range(2):
            for b in range(2):
                face = []
                for u, v in CORNERS:
                    x, y = (u + a) * spoke[i] + (v + b) * spoke[(i + 1) % n]
                    xy = (round(float(x), 10), round(float(y), 10))
                    if xy not in vertex_ids:
                        vertex_ids[xy] = len(vertices)
                        vertices.append([x, y, 0.15 * x * y + 0.1 * x**2])
                    face.append(vertex_ids[xy])
                faces.append(face)
    return vertices, faces


def _tilted(data, cosine, edge):
    """Independent Bernstein product for c(1+3s)(1-s)^3, allowing reversed edges."""
    p = len(data) - 1
    q = np.array([1.0, 1.0, 0.0, 0.0, 0.0])
    if edge == 3:
        q = -q[::-1]
    out = np.zeros((p + 5, data.shape[1]))
    for i in range(p + 1):
        for j in range(5):
            out[i + j] += cosine * q[j] * comb(4, j) * comb(p, i) / comb(p + 4, i + j) * data[i]
    return out


def base_extraction(s):
    """Test full base traces and the selected first and second order gluing equations."""
    t = s._topology.refined
    nets = []
    g2 = s.corner_rule == "g2"
    p = (9 if g2 else 5) if s._regular else 3
    for i in range(len(t.faces)):
        ids, matrix = s._cells[i // 4, i % 4]
        if len(matrix) != p + 1:
            lift = elevation(len(matrix) - 1, p)
            matrix = restrict(matrix, lift, lift)
        coeff = np.zeros((p + 1, p + 1, s._base.size))
        coeff[:, :, ids] = matrix
        nets.append(np.rot90(coeff, -(i % 4)))
    table = np.vstack(nets).reshape(-1, s._base.size)
    assert np.min(table) >= 0
    np.testing.assert_allclose(table.sum(axis=1), 1, atol=2e-15, rtol=0)
    assert np.linalg.matrix_rank(table) == s._base.size
    errors = []
    for eid, pair in enumerate(t.edge_faces):
        if len(pair) == 1:
            continue
        a, b = [np.rot90(nets[f], -t.face_edges[f].index(eid)) for f in pair]
        b = b[::-1]
        across = a[:, 1] + b[:, 1] - 2 * a[:, 0]
        f = pair[0]
        k = t.face_edges[f].index(eid)
        cosine = s._regular.get(divmod(f, 4))
        if g2:
            # D+ + D- = 2a R' and E+ - E- = 4a U', with U=(D+ - D-)/2.
            # Normalize the residuals by p and p(p-1), respectively.
            first = (a[:, 1] - a[:, 0]) - (b[:, 1] - b[:, 0])
            second = a[:, 2] - b[:, 2] - 2 * first - (a[:, 0] - b[:, 0])
            if cosine is not None and k in (0, 3):
                lift = elevation(p, p + 3)
                across = lift @ across - 2 * _tilted(np.diff(a[:, 0], axis=0), cosine, k)
                second = lift @ second - (2 * p / (p - 1)) * _tilted(
                    np.diff(first, axis=0), cosine, k
                )
            across = np.vstack((across, second))
        elif cosine is not None and k in (0, 3):
            # Multiply the trace derivative by (1-s)^2, or by -s^2 if
            # the edge runs toward the pole. Divide both sides by p.
            shift, sign = (0, 1) if k == 0 else (2, -1)
            across = elevation(p, p + 1) @ across
            ratios = np.array([comb(p - 1, i) / comb(p + 1, i + shift) for i in range(p)])
            across[shift : shift + p] -= (2 * sign * cosine * ratios[:, None]) * np.diff(
                a[:, 0], axis=0
            )
        errors.append(max(abs(a[:, 0] - b[:, 0]).max(), abs(across).max()))
    assert max(errors) < 2e-15
    return len(errors), max(errors)


def edge_sites(i, t):
    a, b = np.array(CORNERS[i]), np.array(CORNERS[(i + 1) % 4])
    return a[:, None] * (1 - t) + b[:, None] * t


def seam_error(s, smooth):
    t = s._topology
    samples = np.linspace(0, 1, 33)
    worst = 0
    for eid, pair in enumerate(t.edge_faces):
        if len(pair) == 1:
            continue
        f, g = pair
        a = edge_sites(t.face_edges[f].index(eid), samples)
        b = edge_sites(t.face_edges[g].index(eid), 1 - samples)
        pa, pb = s.point(f, *a), s.point(g, *b)
        assert abs(pa - pb).max() < 3e-14
        if smooth:
            worst = max(worst, abs(s.normal(f, *a) - s.normal(g, *b)).max())
    assert worst < 2e-11
    return worst


def shape_error(s):
    """Compare full model-space operators, including both sides of internal chart splits."""
    t = s._topology.refined
    samples = np.linspace(0, 1, 33)
    worst = 0
    for eid, pair in enumerate(t.edge_faces):
        if len(pair) != 2:
            continue
        values = []
        for f, r in zip(pair, (samples, 1 - samples)):
            chart, k = divmod(f, 4)
            edge = (k + t.face_edges[f].index(eid)) % 4
            xy = (edge_sites(edge, r) + np.array(CORNERS[k])[:, None]) / 2
            side = "".join("+" if x else "-" for x in CORNERS[k])
            values.append(s.shape_operator(chart, *xy, side=side))
        worst = max(worst, np.linalg.norm(values[0] - values[1], ord=2, axis=(1, 2)).max())
    return worst


def exercise(name, vertices, faces, *, rule="cubic"):
    rng = np.random.default_rng(713)
    s = SplineMesh(vertices, faces, corner_rule=rule, weights=rng.uniform(0.8, 1.2, len(vertices)))
    edges, error = base_extraction(s)
    for v in range(len(vertices)):
        s.insert_vertex_point(v)
    for f in range(len(faces)):
        s.insert_face_point(f)
    for a, b in s._base.endpoints:
        s.insert_edge_point(a, b)
    for i, p in s.control_points.items():
        if i >= len(vertices):
            s.set_control_point(i, p + 0.002 * rng.normal(size=3))
            s.set_weight(i, rng.uniform(0.96, 1.04))
    normal = seam_error(s, True)
    if rule == "g2":
        jump = shape_error(s)
        print(f"{name} after smooth edits: maximum operator jump {jump:.3g}")
        assert jump < 1e-9
    for a, b in s._base.endpoints:
        if not s.is_creased(a, b):
            h = s.set_crease(a, b)
            s.set_control_point(h, s.control_points[h] + [0.04, 0.02, 0.06])
    seam_error(s, False)
    # Sample enough independent basis rows to detect inactive and dependent
    # handles after simultaneous face, edge, vertex and crease edits.
    rank = sampled_rank(s, rng)
    print(
        f"{name}: {edges} joins, max coefficient error {error:.3g}, "
        f"normal mismatch {normal:.3g}, rank {rank}/{len(s.control_points)}"
    )
    if name == "cube":
        for f in range(len(faces)):
            edit = s.insert_segment(f, "u", 0.53125, 0.375, 0.625)
            assert len(edit.retired) == 1 and len(edit.created) == 26
            points = s.control_points
            for i in edit.created:
                s.set_control_point(i, points[i] + 0.002 * rng.normal(size=3))
                s.set_weight(i, rng.uniform(0.96, 1.04))
        seam_error(s, False)
        rank = sampled_rank(s, rng, centers=True)
        print(f"cube with six LR regions: rank {rank}/{len(s.control_points)}")


def sampled_rank(s, rng, centers=False):
    points = s.control_points
    rows = []
    for f in range(len(s._topology.faces)):
        uv = rng.random((2, 90))
        if centers:
            uv = np.column_stack((uv, rng.uniform(0.25, 0.75, (2, 90))))
        xyz = s.point(f, *uv)
        for (u, v), point in zip(uv.T, xyz):
            weights = s.basis(f, u, v)
            assert min(weights.values()) >= 0 and abs(sum(weights.values()) - 1) < 2e-14
            rows.append([weights.get(i, 0.0) for i in points])
            value = sum(points[k] * w for k, w in weights.items())
            assert np.linalg.norm(value - point) < 2e-13
    rank = np.linalg.matrix_rank(rows)
    assert rank == len(points)
    return rank


def benchmark(rule):
    s = SplineMesh(*cube(), corner_rule=rule)
    rng = np.random.default_rng(14)
    u, v = rng.uniform(0, 0.25, (2, 10000))
    added = []
    for count in (0, 1, 6, 12):
        while len(added) < count:
            k = s.insert_vertex_point(0)
            added.append(k)
            s.set_control_point(k, s.control_points[k] + [0, 0, 0.01 * 4 ** (-len(added))])
        samples = 0.14 * 4.0 ** (-np.arange(13))
        peak = max(len(set(s.basis(0, t, t)).intersection(added)) for t in samples)
        assert peak <= 2
        s.derivatives(0, u, v)
        times = []
        for _ in range(7):
            start = perf_counter()
            s.derivatives(0, u, v)
            times.append(1000 * (perf_counter() - start))
        print(
            f"{count} added, peak {peak}, {len(s._cells)} stored base cells, "
            f"{median(times):.2f} ms per 10k jets"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rule", choices=["cubic", "regular", "g2"], default="cubic")
    rule = parser.parse_args().rule
    check_transfer()
    run = partial(exercise, rule=rule)
    run("cube", *cube())
    run(
        "tetrahedron",
        [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)],
        [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)],
    )
    run(
        "mixed",
        [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0.7)],
        [(0, 1, 2, 3), (1, 4, 2)],
    )
    for valence in (3, 5, 8):
        run(f"open fan {valence}", *fan(valence))
    benchmark(rule)
