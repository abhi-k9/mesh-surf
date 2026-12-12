"""Positive spline extraction from an oriented manifold control cage.

Each macro quad is split into four polynomial cells. Interior vertex projections
operate in disjoint corner cells, even when the original face has several
extraordinary vertices. Use sparse stencils until a single cell is assembled.
"""

from collections import defaultdict
from functools import lru_cache

import numpy as np

from ._corner import regularize
from ._g2 import curvature_continuous
from ._lr import Cell
from ._mesh import Topology

# Corner order follows the face winding. Arrays have u as their first axis.
INTERIOR = ((1, 1), (2, 1), (2, 2), (1, 2))
HALF = np.array(
    ((1, 0, 0, 0), (0.5, 0.5, 0, 0), (0.25, 0.5, 0.25, 0), (0.125, 0.375, 0.375, 0.125))
)
HALVES = (HALF, HALF[::-1, ::-1])
QUARTERS = tuple(inner @ outer for outer in HALVES for inner in HALVES)
CORNERS = ((0, 0), (1, 0), (1, 1), (0, 1))


def restrict(net, u, v):
    return np.einsum("ai,bj,ij...->ab...", u, v, net)


def blend(rows, weights=None):
    out = defaultdict(float)
    if weights is None:
        weights = [1 / len(rows)] * len(rows)
    for row, w in zip(rows, weights):
        for i, x in row.items():
            out[i] += w * x
    return {k: v for k, v in out.items() if v}


def dense(net):
    keys = tuple(sorted({k for row in net.flat for k in row}))
    columns = {k: i for i, k in enumerate(keys)}
    matrix = np.zeros((net.size, len(keys)))
    for j, row in enumerate(net.flat):
        for k, x in row.items():
            matrix[j, columns[k]] = x
    return keys, matrix.reshape(*net.shape, -1)


def _join(topology, nets, vertices=None):
    """Average opposite interior ordinates along edges, then close the vertex fans.

    A second pass on the split mesh preserves the already extracted boundary.
    """
    boundary = defaultdict(list)
    for eid, (a, b) in enumerate(topology.endpoints):
        faces = topology.edge_faces[eid]
        if len(faces) == 1 and vertices is None:
            continue
        for v, other in ((a, b), (b, a)):
            uses = []
            for f in faces:
                i = topology.faces[f].index(v)
                x, y = INTERIOR[i]
                dx, dy = (
                    INTERIOR[(i - 1) % 4]
                    if topology.face_edges[f][i] == eid
                    else INTERIOR[(i + 1) % 4]
                )
                uses.append((f, x, y, 2 * x - dx, 2 * y - dy))
            if len(faces) == 1:
                row = blend([vertices[v], vertices[other]], (2 / 3, 1 / 3))
                boundary[v].append(row)
            else:
                row = blend([nets[f][x, y] for f, x, y, _, _ in uses])
            for f, _, _, u, vv in uses:
                nets[f][u, vv] = row
    for v, faces in enumerate(topology.vertex_faces):
        if not faces or (topology.sharp_neighbors[v] and vertices is None):
            continue
        uses = [(f, *INTERIOR[topology.faces[f].index(v)]) for f in faces]
        if v in boundary:
            row = vertices[v] if len(faces) == 1 else blend(boundary[v])
        else:
            row = blend([nets[f][x, y] for f, x, y in uses])
        for f, x, y in uses:
            nets[f][3 * (x - 1), 3 * (y - 1)] = row


def _fan_order(topology, v):
    """Order incident corners so one sector's incoming edge is the next outgoing."""
    successor = {}
    for f in topology.vertex_faces[v]:
        i = topology.faces[f].index(v)
        edges = topology.face_edges[f]
        successor[edges[i]] = (topology.child_start[f] + i, edges[i - 1])
    e = next(iter(successor))
    for _ in range(len(successor)):
        cell, e = successor[e]
        yield cell


@lru_cache(maxsize=32)
def _projection(n):
    # Wei et al. (2021), eqs. 18–22, positive design mask, beta = 0.4.
    phi = 2 * np.pi / n
    psi = np.angle((1 + 0.4j * np.sin(phi)) * np.exp(-0.5j * phi))
    delta = np.subtract.outer(np.arange(n), np.arange(n)) * phi
    same = (1 + np.cos(delta)) / (2 * n)
    forward = (1 + np.cos(delta + 2 * psi)) / (2 * n)
    return np.block([[same, forward], [forward.T, same]])


def _smooth(cells):
    n = len(cells)
    rows = [net[2, 1] for net in cells] + [net[1, 2] for net in cells]
    center = blend(rows)
    matrix = _projection(n)
    for i, net in enumerate(cells):
        net[1, 1] = center
        net[2, 1] = blend(rows, matrix[i])
        net[1, 2] = blend(rows, matrix[n + i])


def quadrangulate(topology):
    """Return quad topology, original-control stencils and chart IDs for each input face."""
    vertices = [{i: 1.0} for i in range(topology.size)]
    if all(len(f) == 4 for f in topology.faces):
        return topology, vertices, tuple((i,) for i in range(len(topology.faces)))
    # A positive linear quadrangulation, with no independently editable virtual vertices.
    vertices.extend(blend([vertices[a], vertices[b]]) for a, b in topology.endpoints)
    vertices.extend(blend([vertices[i] for i in face]) for face in topology.faces)
    charts = tuple(
        tuple(range(start, start + len(f)))
        for start, f in zip(topology.child_start, topology.faces)
    )
    return topology.refined, vertices, charts


def _cubic_nets(topology, vertices):
    nets = []
    for face in topology.faces:
        net = np.empty((4, 4), dtype=object)
        for i, ij in enumerate(INTERIOR):
            rows = [vertices[face[(i + j) % 4]] for j in range(4)]
            net[ij] = blend(rows, (4 / 9, 2 / 9, 1 / 9, 2 / 9))
        nets.append(net)
    _join(topology, nets, vertices)
    return nets


def _refined_stencils(t, vertices):
    """One tensor refinement, extending the regular even mask to all interior fans."""
    faces = [blend([vertices[v] for v in face]) for face in t.faces]
    mid = [blend([vertices[a], vertices[b]]) for a, b in t.endpoints]
    edges = list(mid)
    for i, pair in enumerate(t.edge_faces):
        if len(pair) == 2:
            edges[i] = blend([mid[i], faces[pair[0]], faces[pair[1]]], (0.5, 0.25, 0.25))
    updated = list(vertices)
    for v, incident in enumerate(t.vertex_faces):
        n = len(incident)
        if t.sharp_neighbors[v]:
            if n == 2:
                a, b = t.sharp_neighbors[v]
                updated[v] = blend([vertices[a], vertices[v], vertices[b]], (0.125, 0.75, 0.125))
        else:
            face = blend([faces[i] for i in incident])
            side = blend([mid[i] for i in t.vertex_edges[v]])
            # A valence-three Catmull-Clark step loses the alternating
            # mode on a cube. Retain an explicit eighth at those vertices.
            keep = 0.125 if n == 3 else 0.25
            a = (1 - keep) / 3
            updated[v] = blend([face, side, vertices[v]], (a, 2 * a, keep))
    return updated + edges + faces


def _curvature_cells(topology, vertices, extraordinary, bounds):
    # The refined mesh separates every pair of poles. Ordinary seams
    # already agree through second order before replacing the spoke rows.
    children = _cubic_nets(topology.refined, _refined_stencils(topology, vertices))
    for v in sorted(extraordinary):
        ring = tuple(_fan_order(topology, v))
        ids, nets = dense(np.stack([children[i] for i in ring]))
        for i, matrix in zip(ring, curvature_continuous(nets)):
            chart, k = divmod(i, 4)
            yield chart, bounds[k], ids, np.rot90(matrix, k)
            children[i] = None
    for i, child in enumerate(children):
        if child is not None:
            chart, k = divmod(i, 4)
            yield chart, bounds[k], *dense(np.rot90(child, k))


def extract(topology, vertices, *, rule="cubic"):
    """Yield four sparse extraction matrices per chart in corner order."""
    for v, faces in enumerate(topology.vertex_faces):
        if topology.sharp_neighbors[v] and len(faces) > 2:
            raise ValueError("a boundary vertex may have at most two incident faces")
        if not topology.sharp_neighbors[v] and len(faces) < 3:
            raise ValueError("an interior vertex needs at least three incident faces")
    extraordinary = {
        v
        for v, faces in enumerate(topology.vertex_faces)
        if len(faces) != 4 and not topology.sharp_neighbors[v]
    }
    affected = {f for v in extraordinary for f in topology.vertex_faces[v]}
    bounds = [Cell(u / 2, (u + 1) / 2, v / 2, (v + 1) / 2) for u, v in CORNERS]
    if rule == "g2" and extraordinary:
        yield from _curvature_cells(topology, vertices, extraordinary, bounds)
        return
    nets = _cubic_nets(topology, vertices)
    # Only incident charts can change. Elsewhere use the directly restricted
    # tensor net, avoiding a second mesh and per-ordinate dictionaries.
    for f, net in enumerate(nets):
        if f in affected:
            continue
        ids, matrix = dense(net)
        for i, (u, v) in enumerate(CORNERS):
            yield f, bounds[i], ids, restrict(matrix, HALVES[u], HALVES[v])
    if not affected:
        return

    charts = sorted(affected)
    local = Topology(topology.size, [topology.faces[f] for f in charts])
    children = []
    for f in charts:
        ids, matrix = dense(nets[f])
        for i, (u, v) in enumerate(CORNERS):
            # Child topology starts at the old corner in a rotated frame.
            half = np.rot90(restrict(matrix, HALVES[u], HALVES[v]), -i)
            child = np.empty((4, 4), dtype=object)
            for x, y in np.ndindex(4, 4):
                if x == 0 or y == 0 or (x < 3 and y < 3):
                    child[x, y] = {k: a for k, a in zip(ids, half[x, y]) if a}
            children.append(child)
    sectors = [tuple(_fan_order(local, v)) for v in sorted(extraordinary)]
    for ring in sectors:
        _smooth([children[i] for i in ring])
    _join(local.refined, children)
    caps = {}
    for ring in sectors:
        for i in ring:
            # Make analytic zeros exact, including for the original cubic rule.
            child = children[i]
            child[0, 0] = child[1, 0] = child[0, 1] = child[1, 1]
        if rule == "regular":
            ids, nets = dense(np.stack([children[i] for i in ring]))
            for i, matrix in zip(ring, regularize(nets)):
                caps[i] = ids, matrix
    for idx, child in enumerate(children):
        i = idx % 4
        ids, matrix = caps[idx] if idx in caps else dense(child)
        yield charts[idx // 4], bounds[i], ids, np.rot90(matrix, i)
