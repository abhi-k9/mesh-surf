"""Bicubic patch evaluation with local subdivision at irregular vertices."""

from functools import cached_property

import numpy as np

from ._mesh import neighborhood


def quadrant(u, v):
    """Child number and its positively oriented square coordinates."""
    if v < 0.5:
        if u < 0.5:
            return 0, 2 * u, 2 * v
        return 1, 2 * v, 2 * (1 - u)
    if u >= 0.5:
        return 2, 2 * (1 - u), 2 * (1 - v)
    return 3, 2 * (1 - v), 2 * u


def basis(t):
    s = 1 - t
    return np.array((s**3, 4 - 6*t*t + 3*t**3, 4 - 6*s*s + 3*s**3, t**3)) / 6


def derivative(t):
    s = 1 - t
    return np.array((-s*s, 3*t*t - 4*t, 4*s - 3*s*s, t*t)) / 2


def normal_field(a, b):
    """Scaled oriented unit normals and a per-site tangent rank mask."""
    sa = np.max(np.abs(a), axis=-1, keepdims=True)
    sb = np.max(np.abs(b), axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        product = np.cross(a / sa, b / sb)
        length = np.linalg.norm(product, axis=-1, keepdims=True)
        regular = length > 64 * np.finfo(float).eps
        return np.where(regular, product / length, np.nan), regular[..., 0]


class UndefinedNormal(ValueError):
    """The requested surface parameters do not determine a normal."""


def unit_normal(a, b):
    normal, regular = normal_field(a, b)
    if np.all(regular):
        return normal
    raise UndefinedNormal("surface normal is undefined at a singular parameter")


# Inner B-spline control points in counterclockwise face order (u, v).
_GRID = np.array(((1, 1), (2, 1), (2, 2), (1, 2)))


def regular_net(t, points, face):
    """Extract a 4x4 tensor net. Reflect ghost rows across cubic crease curves."""
    f, edges = t.faces[face], t.face_edges[face]
    sharp = [e in t.sharp for e in edges]
    for i, v in enumerate(f):
        count = len(t.sharp_neighbors[v])
        if count == 0 and len(t.vertex_faces[v]) == 4:
            continue
        if count >= 3 and sharp[i] and sharp[i - 1]:
            continue  # interpolating corner with one quad in this sector
        if count == 2 and sharp[i] != sharp[i - 1]:
            across = edges[i - 1] if sharp[i] else edges[i]
            other = t.other_face(across, face)
            k = t.faces[other].index(v)
            if any(t.face_edges[other][j] in t.sharp for j in (k, k - 1)):
                continue  # two quads on this side of a crease
        return None

    net = np.empty((4, 4, 3))
    net[_GRID[:, 0], _GRID[:, 1]] = points[list(f)]
    for i, e in enumerate(edges):
        j = (i + 1) % 4
        outward = _GRID[i] - _GRID[i - 1]
        if sharp[i]:
            outer_a = 2 * points[f[i]] - points[f[i - 1]]
            outer_b = 2 * points[f[j]] - points[f[(j + 1) % 4]]
        else:
            other = t.faces[t.other_face(e, face)]
            k = other.index(f[i])
            outer_a, outer_b = points[other[(k + 1) % 4]], points[other[(k + 2) % 4]]
        net[tuple(_GRID[i] + outward)] = outer_a
        net[tuple(_GRID[j] + outward)] = outer_b

    for i, v in enumerate(f):
        j = (i + 1) % 4
        a, b = _GRID[i] - _GRID[i - 1], _GRID[i] - _GRID[j]
        if sharp[i]:
            x = _GRID[i] + b
            diagonal = 2 * net[tuple(x)] - net[tuple(x - a)]
        elif sharp[i - 1]:
            x = _GRID[i] + a
            diagonal = 2 * net[tuple(x)] - net[tuple(x - b)]
        else:
            others = {face, t.other_face(edges[i], face), t.other_face(edges[i - 1], face)}
            opposite = next(k for k in t.vertex_faces[v] if k not in others)
            ring = t.faces[opposite]
            diagonal = points[ring[(ring.index(v) + 2) % 4]]
        net[tuple(_GRID[i] + a + b)] = diagonal
    return net


def vertex_ring(t, points, face, i):
    """Subdivision restricted to the center, edge neighbors and face diagonals."""
    v = t.faces[face][i]
    es, fs = t.vertex_edges[v], t.vertex_faces[v]
    n = len(es)
    eid_col = {eid: j + 1 for j, eid in enumerate(es)}
    fid_col = {fid: j + n + 1 for j, fid in enumerate(fs)}
    ident = np.eye(1 + n + len(fs))
    matrix = np.empty_like(ident)
    coords = [points[v]]
    for e in es:
        a, b = t.endpoints[e]
        coords.append(points[a if v == b else b])
    for fi in fs:
        f, fe = t.faces[fi], t.face_edges[fi]
        j = f.index(v)
        a, b = eid_col[fe[j]], eid_col[fe[j - 1]]
        d = fid_col[fi]
        matrix[d] = (ident[0] + ident[a] + ident[b] + ident[d]) / 4
        coords.append(points[f[(j + 2) % 4]])
    sharp = []
    for e in es:
        k = eid_col[e]
        pair = ident[0] + ident[k]
        if e in t.sharp:
            sharp.append(k)
            matrix[k] = pair / 2
        else:
            left, right = t.edge_faces[e]
            matrix[k] = (pair + matrix[fid_col[left]] + matrix[fid_col[right]]) / 4
    if len(sharp) >= 3:
        matrix[0] = ident[0]
    elif len(sharp) == 2:
        matrix[0] = (6 * ident[0] + ident[sharp[0]] + ident[sharp[1]]) / 8
    else:
        matrix[0] = (matrix[n + 1:].mean(axis=0) + ident[1:n + 1].mean(axis=0)
                     + (n - 2) * ident[0]) / n
    outgoing = eid_col[t.face_edges[face][i]]
    incoming = eid_col[t.face_edges[face][i - 1]]
    return matrix, np.asarray(coords), outgoing, incoming, sharp, fid_col[face]


def vertex_sample(t, points, face, i, normal):
    matrix, coords, a, b, sharp, diag = vertex_ring(t, points, face, i)
    offsets = coords[1:] - coords[0]
    # Remove translation. The relative coordinates after a step are D @ offsets.
    d = matrix[1:, 1:] - matrix[0, 1:]
    if not normal:
        # Sum the movement of the central point over all subsequent subdivisions.
        weights = np.linalg.solve((np.eye(len(d)) - d).T, matrix[0, 1:])
        return coords[0] + weights @ offsets
    if a in sharp and b in sharp:
        va, vb = offsets[a - 1], offsets[b - 1]
        if len(sharp) >= 3:
            return unit_normal(va, vb)
        # A single-face sector on a cubic crease has a repeated 1/4 mode.
        # Its curvature vector supplies the transverse direction; for a
        # straight crease the sector diagonal supplies it instead.
        tangent = va - vb
        try:
            return unit_normal(tangent, va + vb)
        except ValueError:
            return unit_normal(tangent, offsets[diag - 1])

    # Sample oriented interior chords in this face. Including the diagonal
    # captures transverse modes even when a boundary tangent decays faster
    # than the two interior tangent modes of an extraordinary sector.
    directions = np.eye(len(d))
    along = directions[a - 1] - directions[b - 1]
    inside = directions[diag - 1]
    frame = np.array((along / np.linalg.norm(along), inside))
    return _characteristic_normal(d, frame, offsets)


def _characteristic_normal(d, frame, offsets):
    # QR iteration on stencils prevents loss of the second tangent mode.
    for _ in range(160):
        first, second = frame @ d
        first /= np.linalg.norm(first)
        second -= (second @ first) * first
        second /= np.linalg.norm(second)
        new = np.array((first, second))
        residual = new - (new @ frame.T) @ frame
        frame = new
        if np.max(np.abs(residual)) < 2e-14:
            return unit_normal(*(frame @ offsets))

    # At crease junctions the subdivision matrix can have a Jordan block.
    # The leading oriented area then has the form rho**k * (A + k*B).
    # A scaled forward difference removes A and gives the limiting B.
    # Restrict eigenvalues to the sector that can affect these stencils.
    active = np.any(frame != 0, axis=0)
    block = d[np.ix_(active, active)]
    eig = np.sort(np.abs(np.linalg.eigvals(block)))[::-1]
    eig[np.abs(eig - 0.5) < 1e-7] = 0.5
    rho = eig[0] * eig[1]
    area = np.outer(frame[0], frame[1]) - np.outer(frame[1], frame[0])
    leading = d.T @ area @ d / rho - area
    size = np.max(np.abs(leading))
    if size and np.max(np.abs(d.T @ leading @ d / rho - leading)) < size * 1e-9:
        # Contract the limiting oriented area with the three coordinate pairs.
        extent = np.max(np.abs(offsets))
        geometry = offsets / extent if extent else offsets
        projected = geometry.T @ leading @ geometry
        n = projected[[1, 2, 0], [2, 0, 1]]
        if np.max(np.abs(n)) > 1e-11 * size:
            return n / np.linalg.norm(n)
        # A straight crease can annihilate B in modeling coordinates.
        return unit_normal(*(frame @ offsets))
    # Closely spaced ordinary modes at high valence need more QR iterations.
    for _ in range(4096):
        q, r = np.linalg.qr((frame @ d).T)
        new = q.T * np.sign(np.diag(r))[:, None]
        residual = new - (new @ frame.T) @ frame
        frame = new
        if np.max(np.abs(residual)) < 2e-14:
            return unit_normal(*(frame @ offsets))
    raise ArithmeticError("extraordinary tangent plane did not converge")


class Patch:
    def __init__(self, topology, points, face, origin=0.0, scale=1.0):
        self.topology = topology
        self.points = points
        self.face = face
        self.origin = origin
        self.scale = scale
        self.children = {}
        self.limits = {}

    @cached_property
    def net(self):
        return regular_net(self.topology, self.points, self.face)

    @cached_property
    def split(self):
        t, p, fi = neighborhood(self.topology, self.points, self.face)
        # Work in a moving local frame so tiny tangents near an extraordinary
        # vertex survive cancellation even at very small parameter distances.
        center = p[t.faces[fi][0]]
        offsets = p - center
        extent = np.max(np.abs(offsets)) or 1.0
        origin = self.origin + self.scale * center
        return t.refined, t.subdivide(offsets / extent), t.child_start[fi], origin, self.scale * extent

    def child(self, i):
        if i not in self.children:
            t, p, start, origin, scale = self.split
            self.children[i] = Patch(t, p, start + i, origin, scale)
        return self.children[i]

    def locate(self, u, v):
        patch = self
        while patch.net is None:
            if u in (0, 1) and v in (0, 1):
                break
            i, u, v = quadrant(u, v)
            patch = patch.child(i)
        return patch, u, v

    def vertex(self, u, v, normal):
        i = ((0, 1), (3, 2))[int(v)][int(u)]
        key = i, normal
        if key not in self.limits:
            self.limits[key] = vertex_sample(self.topology, self.points, self.face, i, normal)
        result = self.limits[key]
        return result.copy() if normal else self.origin + self.scale * result

    def position(self, bu, bv):
        values = np.einsum('i...,j...,ijc->...c', bu, bv, self.net)
        return self.origin + self.scale * values

    def normal(self, u, v, bu, bv):
        # Center before differentiation to avoid mixing translation into tangents.
        net = self.net - self.net[1, 1]
        du = np.einsum('i...,j...,ijc->...c', derivative(u), bv, net)
        dv = np.einsum('i...,j...,ijc->...c', bu, derivative(v), net)
        return unit_normal(du, dv)
