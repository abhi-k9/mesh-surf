"""Orientation, vertex links, boundary walks and explicit trim shell assembly."""

import unittest
from collections import Counter
from dataclasses import replace
from itertools import pairwise

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from mesh_surf import (
    TrimMesh,
    assemble_shell,
    check_shell,
    classify_solid,
    intersection_graph,
    synchronize_trims,
)

if __package__:
    from .test_g2 import cube
    from .test_isolation import graph
    from .test_spatial import bowl, mixed, plane
    from .test_sync import views
    from .test_trim import whole
else:
    from test_g2 import cube
    from test_isolation import graph
    from test_spatial import bowl, mixed, plane
    from test_sync import views
    from test_trim import whole


TETRA = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
OUTWARD = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])


def torus(n, m):
    u, v = np.mgrid[0:n, 0:m]
    a, b = u * 2 * np.pi / n, v * 2 * np.pi / m
    vertices = np.stack(
        ((2 + np.cos(b)) * np.cos(a), (2 + np.cos(b)) * np.sin(a), np.sin(b)), axis=2
    )
    p = u * m + v
    q = np.roll(p, -1, 0)
    r = np.roll(q, -1, 1)
    s = np.roll(p, -1, 1)
    return vertices.reshape(-1, 3), np.stack((p, q, r, p, r, s), axis=2).reshape(-1, 3)


def square(points):
    return TrimMesh(
        np.asarray(points, float),
        np.array([[0, 1, 2], [2, 3, 0]]),
        np.array([[[0, 0], [1, 0], [1, 1]], [[1, 1], [0, 1], [0, 0]]], float),
        np.full(2, -1),
        np.zeros(2, int),
        np.array([[0, 1], [1, 2], [2, 3], [3, 0]]),
        0.0,
        False,
    )


def box():
    xyz = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
    )
    sides = [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    meshes = [square(xyz[side]) for side in sides]
    unmatched = {}
    joins = []
    for i, side in enumerate(sides):
        for a, b in pairwise(side + side[:1]):
            key = tuple(sorted((a, b)))
            chain = i, [side.index(j) for j in key]
            if key in unmatched:
                joins.append((unmatched.pop(key), chain))
            else:
                unmatched[key] = chain
    return meshes, joins


class ShellTests(unittest.TestCase):
    def consistent(self, s):
        self.assertFalse(s.issues)
        edges = Counter(zip(s.triangles.ravel(), s.triangles[:, [1, 2, 0]].ravel()))
        self.assertTrue(all(n == 1 for n in edges.values()))
        free = {(a, b) for a, b in edges if (b, a) not in edges}
        self.assertEqual(set(map(tuple, s.boundary_edges)), free)
        self.assertEqual(
            Counter(e for loop in s.boundary_loops for e in pairwise(loop)), Counter(free)
        )
        self.assertEqual(s.watertight, not free)
        for loop in s.boundary_loops:
            self.assertEqual(loop[0], loop[-1])
            self.assertEqual(len(set(loop)), len(loop) - 1)
        for array in (s.triangles, s.vertices, s.flipped, s.boundary_edges, *s.vertex_maps):
            self.assertFalse(array.flags.writeable)
        for comp in s.components:
            self.assertTrue(comp.manifold and comp.orientable)
            self.assertFalse(comp.faces.flags.writeable or comp.boundary_edges.flags.writeable)
            if comp.watertight:
                a, b, c = s.vertices[s.triangles[comp.faces]].transpose(1, 0, 2)
                self.assertGreater(comp.volume, 0)
                self.assertAlmostEqual(comp.volume, float(np.sum(a * np.cross(b, c))) / 6)
            else:
                self.assertIsNone(comp.volume)

    def test_tetra_all_windings_and_copy(self):
        for bits in range(16):
            triangles = OUTWARD.copy()
            mask = (bits & (1 << np.arange(4))) != 0
            triangles[mask] = triangles[mask, ::-1]
            vertices = TETRA.copy()
            s = check_shell(vertices, triangles)
            self.consistent(s)
            assert_array_equal(s.flipped, mask)
            assert_array_equal(s.triangles, OUTWARD)
            self.assertEqual(s.components[0].euler_characteristic, 2)
            self.assertAlmostEqual(s.components[0].volume, 1 / 6)
            vertices[:] = 0
            triangles[:] = 0
            assert_array_equal(s.vertices, TETRA)
            assert_array_equal(s.triangles, OUTWARD)
            self.assertIsNone(s.uv)

    def test_scales_translation_and_independent_components(self):
        for scale in (1e-90, 1.0, 1e90):
            v = np.vstack((TETRA, TETRA * 0.5 + 0.1)) * scale
            s = check_shell(v, np.vstack((OUTWARD[::-1], OUTWARD[:, ::-1] + 4)))
            self.assertTrue(s.watertight)
            self.assertEqual(len(s.components), 2)
            assert_allclose(
                [c.volume for c in s.components],
                np.array([1, 1 / 8]) * scale**3 / 6,
                rtol=2e-14,
                atol=0,
            )
        s = check_shell(TETRA + [2**45, -(2**47), 2**43], OUTWARD[:, ::-1])
        self.assertAlmostEqual(s.components[0].volume, 1 / 6)
        self.assertTrue(s.flipped.all())

    def test_torus_handles_and_permutations(self):
        vertices, f = torus(21, 9)
        rng = np.random.default_rng(923)
        for _ in range(5):
            rng.shuffle(f)
            change = rng.random(len(f)) < 0.5
            tri = f.copy()
            tri[change] = tri[change, ::-1]
            s = check_shell(vertices, tri)
            self.consistent(s)
            assert_array_equal(s.triangles, f)
            self.assertEqual(s.components[0].genus, 1)
            self.assertEqual(s.components[0].euler_characteristic, 0)

    def test_open_annulus_with_two_boundary_loops_and_unused_row(self):
        vertices, f = torus(15, 8)
        t = f.reshape(15, 8, 2, 3)[:, :-1].reshape(-1, 3)
        t[::3] = t[::3, ::-1]
        s = check_shell(np.vstack((vertices, [0, 0, 0])), t)
        self.consistent(s)
        (c,) = s.components
        self.assertFalse(s.flipped[0])
        self.assertEqual(c.vertex_count, len(vertices))
        self.assertEqual(c.genus, 0)
        self.assertEqual([len(loop) for loop in c.boundary_loops], [16, 16])
        self.assertEqual(len(c.boundary_edges), 30)

    def test_pinch_even_when_every_edge_has_two_uses(self):
        vertices = np.vstack((TETRA, -TETRA[1:]))
        f = np.vstack((OUTWARD, np.array([0, 4, 5, 6])[OUTWARD]))
        s = check_shell(vertices, f)
        self.assertFalse(s.watertight)
        self.assertEqual(s.boundary_edges.shape, (0, 2))
        self.assertEqual(len(s.components), 2)
        (issue,) = s.issues
        self.assertEqual((issue.reason, issue.vertices), ("disconnected_fan", (0,)))
        self.assertEqual(len(issue.faces), 6)
        for c in s.components:
            self.assertEqual(c.issues, (issue,))
            self.assertFalse(c.manifold or c.watertight)
            self.assertIsNone(c.genus)
            self.assertIsNone(c.volume)

    def test_nonmanifold_edge_and_duplicate_faces(self):
        v = np.vstack((TETRA, [0, -1, 0]))
        t = [[0, 1, 2], [1, 0, 3], [1, 0, 4]]
        s = check_shell(v, t)
        self.assertEqual(len(s.components), 1)
        self.assertEqual(len(s.boundary_edges), 6)
        (issue,) = s.issues
        self.assertEqual(
            (issue.reason, issue.vertices, issue.faces), ("nonmanifold_edge", (0, 1), (0, 1, 2))
        )
        self.assertFalse(s.boundary_loops or s.flipped.any())
        s = check_shell(v, [[1, 0, 2], [0, 1, 2]])
        self.assertEqual(s.issues[0].reason, "duplicate_face")
        self.assertFalse(s.watertight)

    def test_mobius_is_manifold_but_not_orientable(self):
        v, t = torus(9, 4)
        rows = t.reshape(9, 4, 2, 3)[:, 0].reshape(-1, 3)
        rows[-2:] = [[32, 1, 0], [32, 0, 33]]
        s = check_shell(v, rows)
        (c,) = s.components
        self.assertTrue(c.manifold)
        self.assertFalse(c.orientable)
        self.assertIsNone(c.genus)
        self.assertEqual(c.euler_characteristic, 0)
        self.assertEqual(len(s.boundary_edges), 18)
        self.assertFalse(s.boundary_loops)
        self.assertEqual({i.reason for i in s.issues}, {"orientation_conflict"})
        assert_array_equal(s.triangles, rows)

    def test_skinny_triangle_all_corner_orders(self):
        v = [[-1, 0, 0], [1, 0, 0], [0, 1e-14, 0]]
        for face in ([0, 1, 2], [2, 0, 1], [1, 2, 0], [2, 1, 0]):
            s = check_shell(v, [face])
            (issue,) = s.issues
            self.assertEqual(issue.reason, "degenerate_face")
            self.assertEqual(len(s.boundary_loops), 1)

    def test_degenerate_face_and_ambiguous_volume(self):
        v = TETRA.copy()
        v[3] = v[1]
        s = check_shell(v, OUTWARD)
        self.assertFalse(s.watertight)
        self.assertEqual([i.reason for i in s.issues], ["degenerate_face"] * 2)
        v[3] = [1, 1, 0]
        s = check_shell(v, OUTWARD)
        self.assertFalse(s.watertight)
        self.assertEqual(s.issues[0].reason, "indeterminate_volume")
        self.assertIsNone(s.components[0].volume)
        self.assertEqual(s.components[0].genus, 0)

    def test_assemble_synced_cap_keeps_source_addresses(self):
        a, b = bowl(-0.04), plane()
        g = intersection_graph(a, b, chord_tolerance=0.005)
        pair = synchronize_trims(
            *views(a, b, g, (0.33, 0.67), (0.33, 0.67)), gap_tolerance=0.0005, chord_tolerance=0.004
        )
        self.assertFalse(pair.issues)
        s = assemble_shell(pair)
        self.consistent(s)
        self.assertTrue(s.watertight)
        self.assertEqual(s.components[0].genus, 0)
        self.assertEqual(len(s.vertices), len(pair.first.vertices))
        for i, m in enumerate((pair.first, pair.second)):
            rows = s.sources == i
            self.assertTrue((s.flipped[rows] == (i == 0)).all())
            assert_array_equal(s.charts[rows], m.charts)
            assert_array_equal(s.regions[rows], m.regions)
            assert_array_equal(s.uv[rows], m.uv[:, ::-1] if i == 0 else m.uv)
            x, y = s.uv[rows].transpose(2, 0, 1)
            assert_allclose(
                pair.views[i].point(x, y), s.vertices[s.triangles[rows]], atol=1e-8, rtol=0
            )
        for array in (s.sources, s.uv, s.regions, s.charts):
            self.assertFalse(array.flags.writeable)
        self.assertFalse(assemble_shell(pair.first).watertight)
        assert_array_equal(assemble_shell(pair.first, pair.second).triangles, s.triangles)

    def test_figure_eight_fan_inside_one_component(self):
        a = graph(lambda u, v: (v - 0.5) ** 2 + (u - 0.5) ** 2 * ((u - 0.5) ** 2 - 0.36**2), 4)
        b = plane()
        pair = synchronize_trims(
            *views(a, b, intersection_graph(a, b, chord_tolerance=0.005), (0.1, 0.1), (0.1, 0.1)),
            chord_tolerance=0.005,
        )
        s = assemble_shell(pair)
        self.assertEqual(len(s.components), 1)
        (issue,) = s.issues
        self.assertEqual(issue.reason, "disconnected_fan")
        (v,) = issue.vertices
        assert_allclose(s.vertices[v], [0.5, 0.5, 0], atol=1e-10)

    def test_mixed_cage_keeps_each_chart_address(self):
        cage = mixed()
        mesh = whole(cage).tessellate(chord_tolerance=0.005)
        # Reverse scattered triangles, keeping the first triangle as an anchor.
        tri, uv = mesh.triangles.copy(), mesh.uv.copy()
        tri[1::3], uv[1::3] = tri[1::3, ::-1], uv[1::3, ::-1]
        s = assemble_shell(replace(mesh, triangles=tri, uv=uv))
        self.consistent(s)
        self.assertEqual(len(s.boundary_loops), 1)
        self.assertEqual(set(s.charts), set(range(7)))
        assert_array_equal(s.triangles, mesh.triangles)
        for chart in range(7):
            rows = s.charts == chart
            u, v = s.uv[rows].transpose(2, 0, 1)
            assert_allclose(cage.point(chart, u, v), s.vertices[s.triangles[rows]], atol=1e-12)

    def test_closed_spline_cage_and_free_mesh(self):
        mesh = whole(cube()).tessellate(chord_tolerance=0.008)
        sheet = whole(plane()).tessellate()
        s = assemble_shell(mesh, sheet)
        self.consistent(s)
        a, b = s.components
        self.assertTrue(a.watertight)
        self.assertFalse(b.watertight)
        self.assertEqual(a.genus, 0)
        self.assertEqual(len(s.boundary_loops), 1)

    def test_crease_edges_follow_join_maps_and_solid_orientation(self):
        meshes, joins = box()
        tagged = [replace(m, crease_edges=m.boundary_edges) for m in meshes]
        self.assertIsNone(assemble_shell(meshes[0], tagged[1]).crease_edges)
        shell = assemble_shell(*tagged, joins=joins)
        self.assertTrue(shell.watertight)
        self.assertFalse(shell.crease_edges.flags.writeable)
        self.assertEqual(shell.crease_edges.shape, (12, 2))
        edges = set(map(tuple, shell.crease_edges))
        for ids, m in zip(shell.vertex_maps, tagged, strict=True):
            for pair in ids[m.crease_edges]:
                self.assertIn(tuple(sorted(pair)), edges)
        solid = classify_solid(shell)
        self.assertTrue(solid.valid)
        self.assertIs(solid.crease_edges, shell.crease_edges)
        for invalid in ([-1, 2], [[0, -1]], [[0, 4]], [[1, 3]], [[0.0, 1.0]], [[0, 0]]):
            with self.assertRaisesRegex(ValueError, "crease edges"):
                assemble_shell(replace(meshes[0], crease_edges=np.array(invalid)))

    def test_six_disjoint_tables_need_explicit_joins(self):
        meshes, joins = box()
        raw = assemble_shell(*meshes)
        self.consistent(raw)
        self.assertEqual(len(raw.components), 6)
        self.assertEqual(len(raw.boundary_edges), 24)
        s = assemble_shell(*meshes, joins=joins, tolerance=0)
        self.consistent(s)
        self.assertTrue(s.watertight)
        self.assertEqual(s.components[0].volume, 1)
        self.assertEqual(len(s.vertices), 8)
        for mesh, ids in zip(meshes, s.vertex_maps, strict=True):
            assert_array_equal(s.vertices[ids], mesh.vertices)
            self.assertFalse(ids.flags.writeable)
        # A single missing face leaves a four-edge rim after sewing.
        partial = [j for j in joins if all(i < 5 for i, _ in j)]
        s = assemble_shell(*meshes[:5], joins=partial)
        self.consistent(s)
        self.assertEqual(len(s.boundary_loops[0]), 5)

    def test_transitive_diameter_and_invalid_chains(self):
        meshes, _ = box()
        for i in (2, 3):
            meshes[i] = replace(meshes[i], vertices=meshes[i].vertices + [i - 1, 0, 0])
        # Vertex 1 in face 0 is linked to face 2 and then to face 3.
        # Each requested gap is one, the endpoint diameter is two.
        joins = [((0, [0, 1]), (2, [0, 1])), ((2, [1, 2]), (3, [0, 3]))]
        with self.assertRaisesRegex(ValueError, "join gap 2"):
            assemble_shell(*meshes, joins=joins, tolerance=1)
        s = assemble_shell(*meshes, joins=joins, tolerance=2)
        self.assertEqual(s.max_join_gap, 2)
        for a, b in (([0], [1]), ([0, 2], [0, 1]), ([0, 1], [1, 2, 3]), ([0, 5], [0, 1])):
            with self.assertRaises(ValueError):
                assemble_shell(*meshes, joins=[((0, a), (1, b))])
        with self.assertRaisesRegex(ValueError, "collapses"):
            assemble_shell(meshes[0], joins=[((0, [0, 1]), (0, [1, 0]))], tolerance=2)

    def test_input_validation(self):
        for tri in ([], [[0, 1]], [[1.1, 2, 3]], [[0, 0, 1]], [[0, 1, -1]], [[0, 1, 4]]):
            with self.assertRaises(ValueError):
                check_shell(TETRA, tri)
        with self.assertRaises(ValueError):
            check_shell([[0, 0, np.nan]], OUTWARD)
        with self.assertRaises(TypeError):
            assemble_shell(object())
        with self.assertRaises(ValueError):
            assemble_shell()
        meshes, _ = box()
        for tolerance in (np.nan, -1, np.inf):
            with self.assertRaises(ValueError):
                assemble_shell(*meshes, tolerance=tolerance)
        with self.assertRaisesRegex(ValueError, "truncated"):
            assemble_shell(replace(meshes[0], truncated=True))
        with self.assertRaisesRegex(ValueError, "metadata"):
            assemble_shell(replace(meshes[0], uv=np.empty((1, 3, 2))))
        a, b = bowl(-0.04), plane()
        g = intersection_graph(a, b, chord_tolerance=0.005)
        failed = synchronize_trims(*views(a, b, g, (0.33, 0.67), (0.33, 0.67)), max_segments=0)
        with self.assertRaisesRegex(ValueError, "unresolved"):
            assemble_shell(failed)
