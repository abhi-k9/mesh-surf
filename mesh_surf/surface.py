"""Editable Catmull-Clark limit surfaces on triangular and quadrilateral cages."""

from collections import OrderedDict, defaultdict
from math import isfinite, sqrt
from operator import index

import numpy as np

from ._mesh import Topology, edge, valid_id
from ._patch import Patch, basis, quadrant


def _triangle_chart(u, v):
    # Bilinear map from a corner square to its barycentric sector:
    # x = s/2 - s*t/6 and y = t/2 - s*t/6, in cyclic barycentric order.
    bary = (1 - (u + v), u, v)
    corner = max(range(3), key=bary.__getitem__)
    x, y = bary[(corner + 1) % 3], bary[(corner + 2) % 3]
    d = 2 * (x - y)
    root = sqrt(max(0, (3 + d)**2 - 24 * x))
    s = 12 * x / (3 + d + root)
    t = 12 * y / (3 - d + root)
    return corner, min(1.0, s), min(1.0, t)


class MeshSurface:
    """An approximating cage. Faces wind counterclockwise as seen from the outside.

    For a quad, (u,v) spans the unit square. For a triangle the barycentric
    weights are (1-u-v,u,v). Supplying corner=i selects the unit-square sector
    from vertex i to the outgoing edge midpoint, face center and incoming
    edge midpoint. On a crease the selected face determines the normal.
    """

    def __init__(self, vertices, faces, *, creases=()):
        points = np.array(vertices, dtype=float, copy=True)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("vertices must be a finite array of shape (n, 3)")
        try:
            faces = [tuple(index(v) for v in f) for f in faces]
            creases = [tuple(index(v) for v in e) for e in creases]
        except TypeError as exc:
            raise ValueError("face and crease indices must be integers") from exc
        if any(len(e) != 2 for e in creases):
            raise ValueError("each crease needs two vertex indices")
        topology = Topology(len(points), faces, creases, validate=True)
        # Keep translation out of the very first subdivision masks, including
        # triangle centroids and extraordinary vertex stencils.
        origin = np.clip(np.zeros(3), points.min(axis=0), points.max(axis=0))
        self._init(points - origin, topology, origin)

    def _init(self, points, topology, origin):
        self._origin = origin
        self._points = points
        self._topology = topology
        self._inserted = {}  # first-level coefficient -> public control ID
        self._coefficients = []
        self._offsets = {}
        self._base_level = None
        self._level = None
        self._patches = OrderedDict()

    @property
    def faces(self):
        """Base cage connectivity, in the same order as the input."""
        return self._topology.faces

    @property
    def creases(self):
        """Explicit crease tags. Open boundaries are also sharp automatically."""
        return self._topology.creases

    @property
    def control_points(self):
        """Current positions by control ID, including locally inserted handles."""
        if not self._coefficients:
            return self._origin + self._points
        return self._origin + np.concatenate((self._points, self._level_points()[self._coefficients]))

    def _base_points(self):
        if self._base_level is None:
            self._base_level = self._topology.subdivide(self._points)
        return self._base_level

    def _level_points(self):
        if self._level is None:
            self._level = self._base_points().copy()
            for k, delta in self._offsets.items():
                self._level[k] += delta
        return self._level

    def _edge(self, a, b):
        t = self._topology
        pair = edge(valid_id(a, t.size, "vertex"), valid_id(b, t.size, "vertex"))
        if pair not in t.edges:
            raise ValueError(f"{pair} is not a cage edge")
        return pair

    def is_creased(self, a, b):
        """Return whether an edge is explicitly sharp or on the boundary."""
        return self._topology.edges[self._edge(a, b)] in self._topology.sharp

    def set_crease(self, a, b, sharp=True):
        """Select a sharp or smooth interior join. Boundary edges stay sharp."""
        pair = self._edge(a, b)
        t = self._topology
        if not sharp and len(t.edge_faces[t.edges[pair]]) == 1:
            raise ValueError("an open boundary is always sharp")
        tags = t.creases | {pair} if sharp else t.creases - {pair}
        if tags != t.creases:
            self._topology = Topology(t.size, t.faces, tags)
            self._base_level = self._level = None
            self._patches.clear()

    def _insert(self, coefficient):
        if coefficient not in self._inserted:
            self._inserted[coefficient] = self._topology.size + len(self._coefficients)
            self._coefficients.append(coefficient)
        return self._inserted[coefficient]

    def insert_face_point(self, face):
        """Activate the face's subdivision coefficient and return its editable ID."""
        face = valid_id(face, len(self.faces), "face")
        return self._insert(self._topology.face_point_id(face))

    def insert_edge_point(self, a, b):
        """Activate an edge coefficient, shared by both incident faces."""
        return self._insert(self._topology.size + self._topology.edges[self._edge(a, b)])

    def set_control_point(self, control, position):
        """Move one cage or inserted control to an absolute position."""
        size = self._topology.size
        control = valid_id(control, size + len(self._coefficients), "control")
        p = np.asarray(position, dtype=float)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError("position must be a finite 3-vector")
        p = p - self._origin
        if control < size:
            self._points[control] = p
            self._base_level = self._level = None
        else:
            k = self._coefficients[control - size]
            self._offsets[k] = p - self._base_points()[k]
            if self._level is not None:
                self._level[k] = p
        self._patches.clear()

    def child_face(self, face, corner):
        """Face ID in refined() corresponding to one corner sector of this face."""
        face = valid_id(face, len(self.faces), "face")
        corner = valid_id(corner, len(self.faces[face]), "corner")
        return self._topology.child_start[face] + corner

    def refined(self):
        """Return an independent, shape-equivalent quad cage one level finer."""
        result = MeshSurface.__new__(MeshSurface)
        result._init(self._level_points().copy(), self._topology.refined, self._origin)
        return result

    def _locate(self, face, u, v, corner):
        face = valid_id(face, len(self.faces), "face")
        u, v = float(u), float(v)
        if not (isfinite(u) and isfinite(v) and 0 <= u <= 1 and 0 <= v <= 1):
            raise ValueError("face coordinates must be finite and between zero and one")
        if corner is None:
            if len(self.faces[face]) == 4:
                corner, u, v = quadrant(u, v)
            else:
                if u + v > 1:
                    raise ValueError("triangle coordinates require u + v <= 1")
                corner, u, v = _triangle_chart(u, v)
        fid = self.child_face(face, corner)
        if fid in self._patches:
            self._patches.move_to_end(fid)
        else:
            self._patches[fid] = Patch(self._topology.refined, self._level_points(), fid)
            if len(self._patches) > 256:
                self._patches.popitem(last=False)
        return self._patches[fid].locate(u, v)

    def point(self, face, u, v, *, corner=None):
        """Evaluate a point on the limit surface in modeling coordinates."""
        patch, u, v = self._locate(face, u, v, corner)
        if patch.net is None:
            return self._origin + patch.vertex(u, v, False)
        return self._origin + patch.position(basis(u), basis(v))

    def normal(self, face, u, v, *, corner=None):
        """Evaluate the oriented unit limit normal. A degenerate tangent plane raises ValueError."""
        patch, u, v = self._locate(face, u, v, corner)
        if patch.net is None:
            return patch.vertex(u, v, True)
        return patch.normal(u, v, basis(u), basis(v))

    def sample(self, face, uv, *, corner=None):
        """Evaluate (n, 2) parameters and return (points, normals), each of shape (n, 3)."""
        face = valid_id(face, len(self.faces), "face")
        if corner is not None:
            corner = valid_id(corner, len(self.faces[face]), "corner")
        uv = np.asarray(uv, dtype=float)
        if uv.ndim != 2 or uv.shape[1] != 2:
            raise ValueError("uv must have shape (n, 2)")
        points = np.empty((len(uv), 3))
        normals = np.empty_like(points)
        groups = defaultdict(list)
        for i, (u, v) in enumerate(uv):
            patch, u, v = self._locate(face, u, v, corner)
            if patch.net is None:
                points[i] = patch.vertex(u, v, False)
                normals[i] = patch.vertex(u, v, True)
            else:
                groups[patch].append((i, u, v))
        for patch, samples in groups.items():
            indices, u, v = zip(*samples)
            indices = list(indices)
            u, v = np.asarray(u), np.asarray(v)
            bu, bv = basis(u), basis(v)
            points[indices] = patch.position(bu, bv)
            normals[indices] = patch.normal(u, v, bu, bv)
        return self._origin + points, normals
