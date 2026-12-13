"""Oriented manifold connectivity and Catmull-Clark subdivision masks."""

from functools import cached_property
from operator import index

import numpy as np


class Revision:
    """One edit generation. Results can observe edits without retaining the cage."""

    stale = False

    def advance(self):
        self.stale = True
        return Revision()


def edge(a, b):
    return (a, b) if a < b else (b, a)


def valid_id(value, count, name):
    try:
        value = index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if not 0 <= value < count:
        raise ValueError(f"{name} {value} is out of range")
    return value


class Topology:
    def __init__(self, size, faces, creases=(), *, validate=False):
        self.size = size
        self.faces = tuple(tuple(f) for f in faces)
        self.edges = {}
        self.edge_faces = []
        self.vertex_faces = [[] for _ in range(size)]
        self.vertex_edges = [[] for _ in range(size)]
        self.face_edges = []
        self.child_start = []
        count = 0
        seen_faces = set()
        for fi, f in enumerate(self.faces):
            if validate:
                if len(f) not in (3, 4) or len(set(f)) != len(f):
                    raise ValueError("each face needs three or four distinct vertices")
                if frozenset(f) in seen_faces:
                    raise ValueError("duplicate face")
                seen_faces.add(frozenset(f))
            self.child_start.append(count)
            count += len(f)
            fe = []
            for i, a in enumerate(f):
                b = f[(i + 1) % len(f)]
                if validate:
                    valid_id(a, size, "vertex")
                    valid_id(b, size, "vertex")
                key = edge(a, b)
                eid = self.edges.setdefault(key, len(self.edges))
                if eid == len(self.edge_faces):
                    self.edge_faces.append([])
                    self.vertex_edges[a].append(eid)
                    self.vertex_edges[b].append(eid)
                incident = self.edge_faces[eid]
                if validate and incident:
                    if len(incident) >= 2:
                        raise ValueError("non-manifold edge")
                    other = self.faces[incident[0]]
                    if other[(other.index(b) + 1) % len(other)] != a:
                        raise ValueError("faces must have consistent winding")
                incident.append(fi)
                self.vertex_faces[a].append(fi)
                fe.append(eid)
            self.face_edges.append(tuple(fe))

        if not self.faces:
            raise ValueError("at least one face is required")
        self.endpoints = tuple(self.edges)
        self.creases = frozenset(edge(*pair) for pair in creases)
        if self.creases.difference(self.edges):
            raise ValueError("crease must be a cage edge")
        self.sharp = {i for i, fs in enumerate(self.edge_faces) if len(fs) == 1}
        self.sharp.update(self.edges[e] for e in self.creases)
        self.sharp_neighbors = [[] for _ in range(size)]
        for eid in self.sharp:
            a, b = self.endpoints[eid]
            self.sharp_neighbors[a].append(b)
            self.sharp_neighbors[b].append(a)
        if validate:
            self._check_fans()

    def _check_fans(self):
        for v, faces in enumerate(self.vertex_faces):
            if not faces:
                raise ValueError("unused cage vertex")
            seen = set()
            todo = [faces[0]]
            while todo:
                f = todo.pop()
                if f in seen:
                    continue
                seen.add(f)
                i = self.faces[f].index(v)
                for e in (self.face_edges[f][i], self.face_edges[f][i - 1]):
                    todo.extend(n for n in self.edge_faces[e] if n not in seen)
            if len(seen) != len(faces):
                raise ValueError("non-manifold vertex with disconnected face fans")

    def other_face(self, eid, face):
        a, b = self.edge_faces[eid]
        return b if face == a else a

    def face_point_id(self, face):
        return self.size + len(self.edges) + face

    @cached_property
    def refined(self):
        quads = []
        for fi, (f, es) in enumerate(zip(self.faces, self.face_edges)):
            for i, v in enumerate(f):
                quads.append((v, self.size + es[i], self.face_point_id(fi),
                              self.size + es[i - 1]))
        child_creases = []
        for a, b in self.creases:
            mid = self.size + self.edges[a, b]
            child_creases.extend(((a, mid), (mid, b)))
        return Topology(self.face_point_id(len(self.faces)), quads, child_creases)

    @cached_property
    def masks(self):
        return SubdivisionMasks(self)

    def subdivide(self, points):
        return self.masks.apply(points)


class IndexGroups:
    """Packed variable-length incidence lists for vectorized neighborhood means."""

    def __init__(self, groups):
        self.indices = np.fromiter((v for group in groups for v in group), dtype=np.intp)
        sizes = np.fromiter(map(len, groups), dtype=np.intp)
        self.starts = np.cumsum(sizes) - sizes
        self.sizes = sizes[:, None]

    def mean(self, values):
        return np.add.reduceat(values[self.indices], self.starts, axis=0) / self.sizes


class SubdivisionMasks:
    """Topology-dependent indices reused when control positions change."""

    def __init__(self, topology):
        self.faces = IndexGroups(topology.faces)
        self.vertex_faces = IndexGroups(topology.vertex_faces)
        self.vertex_edges = IndexGroups(topology.vertex_edges)
        self.ends = np.asarray(topology.endpoints)
        self.smooth_edges = np.array([e for e in range(len(self.ends)) if e not in topology.sharp],
                                     dtype=np.intp)
        self.edge_faces = np.array([topology.edge_faces[e] for e in self.smooth_edges],
                                   dtype=np.intp).reshape(-1, 2)
        sharp = topology.sharp_neighbors
        self.crease_vertices = np.array([v for v, ns in enumerate(sharp) if len(ns) == 2],
                                        dtype=np.intp)
        self.crease_ends = np.array([sharp[v] for v in self.crease_vertices],
                                    dtype=np.intp).reshape(-1, 2)
        self.smooth_vertices = np.array([v for v, ns in enumerate(sharp) if len(ns) < 2],
                                        dtype=np.intp)

    def apply(self, points):
        face_points = self.faces.mean(points)
        mid = (points[self.ends[:, 0]] + points[self.ends[:, 1]]) * 0.5
        edge_points = mid.copy()
        e = self.smooth_edges
        a, b = self.edge_faces.T
        edge_points[e] = 0.5 * mid[e] + 0.25 * (face_points[a] + face_points[b])

        updated = points.copy()
        v = self.crease_vertices
        a, b = self.crease_ends.T
        updated[v] = (6 * points[v] + points[a] + points[b]) / 8
        v = self.smooth_vertices
        n = self.vertex_faces.sizes[v]
        updated[v] = (self.vertex_faces.mean(face_points)[v] + 2 * self.vertex_edges.mean(mid)[v]
                      + (n - 3) * points[v]) / n
        return np.concatenate((updated, edge_points, face_points))


def neighborhood(topology, points, face):
    """One complete vertex ring of a face, sufficient for its children's rings."""
    fs = sorted({j for v in topology.faces[face] for j in topology.vertex_faces[v]})
    local = {}
    faces = [tuple(local.setdefault(v, len(local)) for v in topology.faces[j]) for j in fs]
    creases = {edge(local[a], local[b])
               for j in fs for eid in topology.face_edges[j]
               for a, b in (topology.endpoints[eid],) if (a, b) in topology.creases}
    return Topology(len(local), faces, creases), points[list(local)], fs.index(face)
