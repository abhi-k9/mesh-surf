"""Intersections of tessellated shells, including their intended adjacency."""

import unittest
from itertools import permutations

import numpy as np
from numpy.testing import assert_allclose

from mesh_surf import (
    assemble_shell,
    check_shell,
    intersection_graph,
    shell_intersections,
    synchronize_trims,
)
from mesh_surf._tessellate import Constraints, _refine
from mesh_surf._triangle_tree import TriangleTree, candidates

if __package__:
    from .test_isolation import graph
    from .test_shell import OUTWARD, TETRA, torus
    from .test_spatial import plane
    from .test_sync import views
else:
    from test_isolation import graph
    from test_shell import OUTWARD, TETRA, torus
    from test_spatial import plane
    from test_sync import views


BASE = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0]], float)
CUT = np.array([[1, 1, -1], [1, 1, 1], [3, 3, 0]], float)


def single(vertices):
    return check_shell(vertices, [[0, 1, 2]])


def neighbors(p):
    return check_shell(np.vstack((BASE, p)), [[0, 1, 2], [1, 0, 3]])


class ShellIntersectionTests(unittest.TestCase):
    def test_crossing_in_both_orders_and_all_windings(self):
        for a, b in ((BASE, CUT), (CUT, BASE)):
            for order in permutations(range(3)):
                r = shell_intersections(single(a[list(order)]), single(b))
                (hit,) = r.contacts
                self.assertFalse(r.clear or r.truncated or r.unresolved)
                self.assertEqual(r.exact_pairs, 1)
                self.assertEqual(hit.kind, "crossing")
                self.assertEqual(hit.faces, (0, 0))
                self.assertEqual(hit.components, (0, 0))
                self.assertEqual(hit.shared_vertices, ())
                self.assertEqual(set(hit.points), {(1, 1, 0), (2, 2, 0)})

    def test_touches_without_shared_ids(self):
        for triangle, expected in [
            ([[1, 1, 0], [1, 2, 1], [2, 1, 1]], {(1, 1, 0)}),
            ([[4, 0, 0], [6, 0, 0], [6, 1, 0]], {(4, 0, 0)}),
            ([[1, 0, 0], [3, 0, 0], [2, -1, 0]], {(1, 0, 0), (3, 0, 0)}),
            ([[1, 1, 0], [1, 2, 0], [1, 1, 1]], {(1, 1, 0), (1, 2, 0)}),
            ([[2, 2, -1], [2, 2, 1], [3, 3, 0]], {(2, 2, 0)}),
        ]:
            (hit,) = shell_intersections(single(BASE), single(triangle)).contacts
            self.assertEqual(hit.kind, "touch")
            self.assertEqual(set(hit.points), expected)

    def test_coplanar_intersection_polygon_and_containment(self):
        a = single([[0, 0, 0], [4, 0, 0], [2, 4, 0]])
        b = single([[0, 3, 0], [4, 3, 0], [2, -1, 0]])
        for x, y in ((a, b), (b, a)):
            (hit,) = shell_intersections(x, y).contacts
            self.assertEqual(hit.kind, "overlap")
            self.assertEqual(len(hit.points), 6)
            self.assertEqual(
                set(hit.points),
                {
                    (1.5, 0, 0),
                    (2.5, 0, 0),
                    (0.75, 1.5, 0),
                    (3.25, 1.5, 0),
                    (1.5, 3, 0),
                    (2.5, 3, 0),
                },
            )
            edges = np.diff(np.array(hit.points + hit.points[:2]), axis=0)
            turns = np.cross(edges[:-1], edges[1:])[:, 2]
            self.assertTrue((turns > 0).all() or (turns < 0).all())
        inside = BASE * 0.25 + [1, 1, 0]
        (hit,) = shell_intersections(single(BASE), single(inside)).contacts
        self.assertEqual(hit.kind, "overlap")
        self.assertEqual(set(hit.points), set(map(tuple, inside)))

    def test_shared_edge_and_duplicate_face(self):
        for p in ([0, -1, 0], [2, 2, 1], [0, 0, -1], [1, 1, 1e-100]):
            self.assertTrue(shell_intersections(neighbors(p)).clear)
        (hit,) = shell_intersections(neighbors([1, 1, 0])).contacts
        self.assertEqual(hit.shared_vertices, (0, 1))
        self.assertEqual(hit.kind, "overlap")
        dup = check_shell(BASE, [[0, 1, 2], [1, 0, 2]])
        (hit,) = shell_intersections(dup).contacts
        self.assertEqual(hit.shared_vertices, (0, 1, 2))
        self.assertEqual(hit.kind, "overlap")

    def test_shared_vertex_can_hide_overlap_or_touch(self):
        cases = [
            ([[-1, 0, 0], [0, -1, 0]], None),
            ([[1, 1, 0], [0, 2, 0]], "overlap"),
            ([[1, 1, -1], [1, 1, 1]], "crossing"),
            ([[1, 1, 0], [1, 1, 1]], "touch"),
            ([[1, 1, 1], [2, 2, 1]], None),
        ]
        for points, kind in cases:
            s = check_shell(np.vstack((BASE, points)), [[0, 1, 2], [3, 0, 4]])
            r = shell_intersections(s)
            self.assertEqual(r.clear, kind is None)
            if kind:
                (hit,) = r.contacts
                self.assertEqual(hit.shared_vertices, (0,))
                self.assertEqual(hit.kind, kind)
                self.assertEqual(hit.components, (0, 1))
                self.assertIn((0, 0, 0), hit.points)

    def test_watertight_but_crossing(self):
        # One tip of a square bipyramid has passed through its far side.
        vertices = [[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0], [0, 0, 2], [1.5, 0, 1]]
        faces = [[i, (i + 1) % 4, j] for j in [4, 5] for i in range(4)]
        shell = check_shell(vertices, faces)
        self.assertTrue(shell.watertight)
        r = shell_intersections(shell)
        self.assertEqual([h.faces for h in r.contacts], [(1, 4), (1, 6), (1, 7)])
        self.assertTrue(all(h.kind == "crossing" and h.components == (0, 0) for h in r.contacts))
        self.assertEqual(r, shell_intersections(shell, shell))
        vertices[-1] = [0, 0, -1]
        self.assertTrue(shell_intersections(check_shell(vertices, faces)).clear)

    def test_component_interference_and_nesting(self):
        first = check_shell(TETRA, OUTWARD)
        for shift, kind in (([0.125] * 3, "crossing"), ([1, 0, 0], "touch"), ([2, 0, 0], None)):
            v = TETRA + shift
            other = check_shell(v, OUTWARD)
            pair = check_shell(np.vstack((TETRA, v)), np.vstack((OUTWARD, OUTWARD + 4)))
            self.assertTrue(pair.watertight)
            r = shell_intersections(first, other)
            s = shell_intersections(pair)
            self.assertEqual(s.clear, kind is None)
            self.assertEqual({h.kind for h in r.contacts}, {kind} if kind else set())
            self.assertEqual(
                [h.faces for h in s.contacts], [(h.faces[0], h.faces[1] + 4) for h in r.contacts]
            )
            self.assertTrue(all(h.components == (0, 1) for h in s.contacts))
        inner = check_shell(TETRA * 0.125 + 0.125, OUTWARD)
        self.assertTrue(shell_intersections(first, inner).clear)

    def test_close_parallel_sheets_and_tiny_crossing(self):
        # These sheets have overlapping boxes. The planes differ by one ulp.
        tilted = BASE.copy()
        tilted[:, 2] = [1, 2, 2]
        above = tilted.copy()
        above[:, 2] = np.nextafter(above[:, 2], np.inf)
        r = shell_intersections(single(tilted), single(above))
        self.assertTrue(r.clear)
        self.assertEqual(r.pairs_checked, 1)
        self.assertEqual(r.exact_pairs, 1)
        above[0, 2] = np.nextafter(1.0, 0.0)
        (hit,) = shell_intersections(single(tilted), single(above)).contacts
        self.assertEqual(hit.kind, "crossing")
        assert_allclose(sorted(hit.points), [[0, 0.8, 1.2], [0.8, 0, 1.2]])

    def test_extreme_scales_and_translation(self):
        for scale, shift in [(1e-170, 0), (1e170, 0), (1, 2**46)]:
            a, b = (single(t * scale + shift) for t in (BASE, CUT))
            (hit,) = shell_intersections(a, b).contacts
            self.assertEqual(hit.kind, "crossing")
            assert_allclose(
                (np.array(sorted(hit.points)) - shift) / scale, [[1, 1, 0], [2, 2, 0]], atol=1e-14
            )

    def test_degenerate_candidates_are_unresolved(self):
        bad = single([[0, 0, 0], [1, 1, 0], [2, 2, 0]])
        r = shell_intersections(single(BASE), bad)
        self.assertFalse(r.clear or r.truncated or r.contacts)
        self.assertEqual(r.unresolved, ((0, 0),))
        self.assertEqual(r.exact_pairs, 0)

    def test_independent_copies_keep_all_contacts_with_a_budget(self):
        a = check_shell(TETRA, OUTWARD)
        b = check_shell(a.vertices, a.triangles)
        r = shell_intersections(a, b)
        self.assertEqual(r.pairs_checked, 16)
        self.assertEqual(len(r.contacts), 16)
        self.assertEqual(sum(h.kind == "overlap" for h in r.contacts), 4)
        self.assertTrue(all(not h.shared_vertices for h in r.contacts))
        partial = shell_intersections(a, b, max_pairs=3)
        self.assertTrue(partial.truncated)
        self.assertEqual(partial.pairs_checked, 3)
        self.assertEqual(len(partial.contacts), 3)
        self.assertTrue(set(partial.contacts) <= set(r.contacts))

    def test_pair_budget_and_validation(self):
        shell = check_shell(TETRA, OUTWARD)
        for n in (0, 1, 5, 6, 7):
            report = shell_intersections(shell, max_pairs=n)
            self.assertEqual(report.truncated, n < 6)
            self.assertEqual(report.clear, n >= 6)
            self.assertEqual(report.pairs_checked, min(n, 6))
        self.assertTrue(shell_intersections(single(BASE), max_pairs=0).clear)
        self.assertTrue(shell_intersections(shell, single(BASE + 10), max_pairs=0).clear)
        for n in [-1, 1.5, np.inf]:
            with self.assertRaises(ValueError):
                shell_intersections(shell, max_pairs=n)
        with self.assertRaises(TypeError):
            shell_intersections(BASE)
        with self.assertRaises(TypeError):
            shell_intersections(shell, BASE)

    def test_tree_matches_brute_force_with_odd_and_unequal_sizes(self):
        rng = np.random.default_rng(462)

        def random(n):
            return check_shell(rng.normal(size=(3 * n, 3)), np.arange(n * 3).reshape(n, 3))

        for n, m in [(1, 1), (3, 1), (2, 67), (13, 29), (177, 183)]:
            first, other = random(n), random(m)
            a = TriangleTree(first)
            for second in (first, other):
                b = a if first is second else TriangleTree(second)
                pairs = [(i, j) for x, y in candidates(a, b) for i, j in zip(x, y, strict=True)]
                p = first.vertices[first.triangles]
                q = second.vertices[second.triangles]
                mask = (p.max(axis=1)[:, None] >= q.min(axis=1)).all(axis=2)
                mask &= (p.min(axis=1)[:, None] <= q.max(axis=1)).all(axis=2)
                if first is second:
                    mask = np.triu(mask, k=1)
                self.assertEqual(sorted(pairs), list(zip(*np.nonzero(mask), strict=True)))

    def test_torus_prunes_and_recovers_without_spurious_contacts(self):
        s = check_shell(*torus(33, 17))
        r = shell_intersections(s)
        self.assertTrue(r.clear)
        self.assertLess(r.pairs_checked, 12 * len(s.triangles))
        self.assertLess(r.exact_pairs, r.pairs_checked // 4)

    def test_synchronized_rim_diagonals_are_sampled_on_both_operands(self):
        center = (0.48, 0.53)
        a = graph(lambda u, v: 1.75 * ((u - 0.48) ** 2 + (v - 0.53) ** 2 - 0.32**2), 2)
        b = plane()
        for x, y in [(a, b), (b, a)]:
            g = intersection_graph(x, y, chord_tolerance=0.005)
            pair = synchronize_trims(
                *views(x, y, g, center, center), gap_tolerance=0.002, chord_tolerance=0.008
            )
            s = assemble_shell(pair)
            self.assertTrue(s.watertight)
            self.assertTrue(shell_intersections(s).clear)
            seam = set(pair.seams[0].vertices)
            for mesh in (pair.first, pair.second):
                edges = mesh.triangles.ravel(), mesh.triangles[:, [1, 2, 0]].ravel()
                on_rim = [
                    tuple(sorted((u, v)))
                    for u, v in zip(*edges, strict=True)
                    if u in seam and v in seam
                ]
                self.assertEqual(
                    sorted(on_rim), sorted(tuple(sorted(e)) for e in mesh.boundary_edges)
                )

    def test_protected_three_edge_loop_needs_an_interior_vertex(self):
        xy = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        state = (np.array([[0, 1, 2]]), xy[None], np.array([-1]), np.array([0]))
        rim = Constraints(
            np.array([[0, 1], [1, 2], [2, 0]]), dict(enumerate(np.column_stack((xy, np.zeros(3)))))
        )
        mesh = _refine(plane(), state, 0.1, 1, 3, rim)
        self.assertFalse(mesh.truncated)
        self.assertEqual(len(mesh.triangles), 3)
        assert_allclose(mesh.vertices[3], [1 / 3, 1 / 3, 0])
        for depth, limit in ((0, 3), (1, 2)):
            self.assertTrue(_refine(plane(), state, 0.1, depth, limit, rim).truncated)
