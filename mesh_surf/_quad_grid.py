"""Recover an oriented rectangular control lattice from quad incidence."""

from operator import index

import numpy as np

from ._mesh import Topology


def control_grid(size, faces, corner):
    try:
        faces = [tuple(index(v) for v in face) for face in faces]
    except TypeError as exc:
        raise ValueError("face indices must be integers") from exc
    if any(len(face) != 4 for face in faces):
        raise ValueError("a spline panel requires a rectangular quad cage")
    topology = Topology(size, faces, validate=True)
    corners = [v for v, fs in enumerate(topology.vertex_faces) if len(fs) == 1]
    if len(corners) != 4:
        raise ValueError("quad cage must have four corners and one rectangular chart")
    corner = min(corners) if corner is None else index(corner)
    if corner not in corners:
        raise ValueError("corner must identify a corner of the cage")
    first = topology.vertex_faces[corner][0]
    k = faces[first].index(corner)
    todo = [(first, k, (0, 0), (1, 0))]
    visited = set()
    coords = {}
    while todo:
        f, k, (u, v), (du, dv) = todo.pop()
        if f in visited:
            continue
        visited.add(f)
        face = faces[f][k:] + faces[f][:k]
        positions = ((u, v), (u + du, v + dv), (u + du - dv, v + dv + du), (u - dv, v + du))
        for vertex, xy in zip(face, positions):
            if coords.setdefault(vertex, xy) != xy:
                raise ValueError("quad cage cannot be unfolded into one rectangular chart")
        for i in range(4):
            eid = topology.face_edges[f][(k + i) % 4]
            if len(topology.edge_faces[eid]) == 2:
                neighbor = topology.other_face(eid, f)
                j = (i + 1) % 4
                a, b = positions[i], positions[j]
                todo.append(
                    (neighbor, faces[neighbor].index(face[j]), b, (a[0] - b[0], a[1] - b[1]))
                )
    if len(coords) != size or len(visited) != len(faces):
        raise ValueError("panel cage must be connected")
    u, v = zip(*coords.values())
    nu, nv = max(u) + 1, max(v) + 1
    if (
        min(u) != 0
        or min(v) != 0
        or nu * nv != size
        or len(set(coords.values())) != size
        or len(faces) != (nu - 1) * (nv - 1)
    ):
        raise ValueError("quad cage must fill one rectangular chart")
    grid = np.empty((nu, nv), dtype=int)
    for vertex, xy in coords.items():
        grid[xy] = vertex
    return grid
