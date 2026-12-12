import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from mesh_surf import MeshSurface


def mixed_strip():
    # Folded sheet, quads to the left of the fold, triangles to the right.
    vertices = [(x, y, 0.8 * max(x - 3, 0)) for y in range(6) for x in range(8)]
    faces, ids = [], {}
    for y in range(5):
        for x in range(7):
            a = 8*y + x
            ids[x, y] = len(faces)
            if x < 3:
                faces.append((a, a+1, a+9, a+8))
            else:
                faces.extend(((a, a+1, a+9), (a, a+9, a+8)))
    return MeshSurface(vertices, faces), ids


def pyramid():
    return MeshSurface([(-1,-1,0), (1,-1,0.1), (1,1,0), (-1,1,-0.1), (0,0,1.8)],
                       [(3,2,1,0), (0,1,4), (1,2,4), (2,3,4), (3,0,4)])


class SurfaceTests(unittest.TestCase):
    def test_regular_grid_matches_independent_uniform_cubic_spline(self):
        rng = np.random.default_rng(12)
        pts = np.array([(x, y, rng.normal()) for y in range(6) for x in range(6)])
        faces = [(i, i+1, i+7, i+6) for y in range(5) for x in range(5) for i in [6*y+x]]
        s = MeshSurface(pts, faces)
        face = 12
        # Uniform cubic B-spline as a matrix polynomial (rows run in v).
        m = np.array([[-1, 3,-3,1], [3,-6,3,0], [-3,0,3,0], [1,4,1,0]]) / 6
        net = pts.reshape(6, 6, 3)[1:5, 1:5]
        for u, v in ((0.1, 0.75), (0, 1), (0.5, 0.5), (0.99, 0.01)):
            a, b = [np.array([q**3, q*q, q, 1]) @ m for q in (u,v)]
            da, db = [np.array([3*q*q, 2*q, 1, 0]) @ m for q in (u,v)]
            du = np.einsum('i,j,jic->c', da, b, net)
            dv = np.einsum('i,j,jic->c', a, db, net)
            cross = np.cross(du, dv)
            assert_allclose(s.point(face,u,v), np.einsum('i,j,jic->c', a,b,net), atol=3e-14)
            assert_allclose(s.normal(face,u,v), cross / np.linalg.norm(cross), atol=3e-14)

    def test_smooth_and_creased_mixed_join(self):
        s, ids = mixed_strip()
        left, right = ids[2,2], ids[3,2]+1
        def join(t):
            return ((left,1,t), (right,0,t))
        for t in (0, 0.17, 0.5, 0.79, 1):
            l, r = join(t)
            assert_allclose(s.point(*l), s.point(*r), atol=2e-14)
            assert_allclose(s.normal(*l), s.normal(*r), atol=3e-13)
        before = s.normal(*join(0.4)[0])
        for y in range(5):
            s.set_crease(8*y+3, 8*y+11)
        steep = np.array([-0.8,0,1]) / np.hypot(0.8,1)
        for t in (0, 0.17, 0.5, 0.79, 1):
            l, r = join(t)
            assert_allclose(s.point(*l), [3,2+t,0], atol=2e-14)
            assert_allclose(s.point(*l), s.point(*r), atol=2e-14)
            assert_allclose(s.normal(*l), [0,0,1], atol=2e-13)
            assert_allclose(s.normal(*r), steep, atol=2e-13)
        for y in range(5):
            s.set_crease(8*y+11, 8*y+3, False)
        assert_allclose(s.normal(*join(0.4)[0]), before, atol=2e-14)

    def test_insert_then_edit_single_local_coefficient(self):
        s, ids = mixed_strip()
        near, far = ids[2,2], ids[6,4]
        samples = [(near,0.8,0.3), (near,1,0.6), (ids[3,2]+1,0,0.6), (far,0.2,0.5)]
        pts = [s.point(*q) for q in samples]
        normals = [s.normal(*q) for q in samples]
        face = s.insert_face_point(near)
        a, b = 19, 27
        mid = s.insert_edge_point(a,b)
        self.assertEqual(mid, s.insert_edge_point(b,a))
        self.assertEqual(face, s.insert_face_point(near))
        self.assertEqual(len(s.control_points), 50)
        for q, p, n in zip(samples, pts, normals):
            assert_array_equal(s.point(*q), p)
            assert_array_equal(s.normal(*q), n)
        for k in [face,mid]:
            p = s.control_points[k]
            s.set_control_point(k, p + [0,0,0.6])
            self.assertGreater(s.point(*samples[0])[2], pts[0][2] + 0.01)
            assert_array_equal(s.point(*samples[-1]), pts[-1])
            assert_allclose(s.point(*samples[1]), s.point(*samples[2]), atol=2e-14)
            assert_allclose(s.normal(*samples[1]), s.normal(*samples[2]), atol=2e-13)
            s.set_control_point(k, p)
        s.set_control_point(18,s.control_points[18]+[0,0,1])
        self.assertGreater(s.point(*samples[0])[2], pts[0][2] + 0.01)
        assert_array_equal(s.point(*samples[-1]), pts[-1])

    def test_full_refinement_including_creases_darts_and_hierarchical_edits(self):
        s = pyramid()
        for a,b in ((0,1),(1,2),(1,4)):
            s.set_crease(a,b)
        handle = s.insert_edge_point(0,1)
        s.set_control_point(handle, s.control_points[handle]+[0.1,0.03,0.2])
        face_handle = s.insert_face_point(2)
        s.set_control_point(face_handle, s.control_points[face_handle]+[0.2,0,0.15])
        fine = s.refined()
        self.assertEqual(len(fine.faces), 16)
        for face, vertices in enumerate(s.faces):
            for corner in range(len(vertices)):
                child = s.child_face(face, corner)
                for uv in [(0,0),(0.97,0.03),(0.25,0.61),(1,1),(0,0.7),(1,0.55)]:
                    assert_allclose(s.point(face,*uv,corner=corner), fine.point(child,*uv), atol=2e-14)
                    assert_allclose(s.normal(face,*uv,corner=corner), fine.normal(child,*uv), atol=2e-12)
        p = s.point(2,0.3,0.2)
        fine.set_control_point(0, [7,3,1])
        assert_array_equal(s.point(2,0.3,0.2), p)

    def test_extraordinary_limit_and_oriented_normals(self):
        # Triangular bipyramid, valence seven at the poles.
        angles = np.arange(7) * (2*np.pi/7)
        ring = [(np.cos(t), np.sin(t), 0) for t in angles]
        pts = ring + [(0,0,1.5),(0,0,-1)]
        faces = ([(i,(i+1)%7,7) for i in range(7)]
                 + [((i+1)%7,i,8) for i in range(7)])
        s = MeshSurface(pts, faces)
        p = s.point(0,0,1)
        self.assertTrue(0 < p[2] < 1.5)
        for i in range(7):
            assert_allclose(s.point(i,0,1), p, atol=1e-14)
            assert_allclose(s.normal(i,0,1), [0,0,1], atol=2e-13)
        # The face center of a triangle is another extraordinary vertex.
        n = s.normal(0,1,1,corner=0)
        for c in (1,2):
            assert_allclose(s.normal(0,1,1,corner=c), n, atol=2e-13)
        for f,u,v in ((0,0.3,0.21),(9,0.27,0.64)):
            h = 1e-6
            a = s.point(f,u+h,v)-s.point(f,u-h,v)
            b = s.point(f,u,v+h)-s.point(f,u,v-h)
            cross = np.cross(a,b)
            assert_allclose(s.normal(f,u,v), cross / np.linalg.norm(cross), atol=3e-9)

    def test_batch_evaluation_orders_samples_and_observes_edits(self):
        s = pyramid()
        uv = np.array([(0,0), (0.74,0.04), (0.23,0.25), (1/3,1/3), (0.1,0.86), (0,0)])
        for face, corner in ((0,None), (1,None), (2,0)):
            p, n = s.sample(face, uv, corner=corner)
            assert_allclose(p, [s.point(face,*q,corner=corner) for q in uv], atol=3e-14)
            assert_allclose(n, [s.normal(face,*q,corner=corner) for q in uv], atol=3e-14)
        p, _ = s.sample(2, uv)
        s.set_control_point(4, [0.1,0,2.3])
        edited, _ = s.sample(2, uv)
        self.assertGreater(np.max(np.abs(edited - p)), 0.1)
        self.assertEqual(s.sample(0, np.empty((0,2)))[0].shape, (0,3))

    def test_local_coordinates_close_to_extraordinary_vertex(self):
        s = pyramid()
        n = s.normal(0,0,0)
        for distance in (1e-10,1e-16,1e-32):
            assert_allclose(s.normal(0,distance,distance), n, atol=3e-10)

    def test_crease_junction_normal_in_two_face_sector(self):
        vertices = np.array([(0,0,0), (1,0,0), (1,1,0.2), (0,1,0.4),
                             (-1,0.3,0.2), (-1,-0.1,0.1), (-1.5,-0.2,-0.6), (2,0.4,0)])
        s = MeshSurface(vertices, [(0,1,7,2),(0,2,3,4),(0,4,6,5)], creases=[(0,4)])
        expected = np.cross(vertices[1],vertices[4])
        expected /= np.linalg.norm(expected)
        for face in (0,1):
            assert_allclose(s.normal(face,0,0), expected, atol=2e-12)

    def test_translation_of_mixed_cage_and_inserted_handles(self):
        vertices = np.array([(i, j, i * j / 4) for i in range(6) for j in range(6)])
        faces = [(k, k + 6, k + 7, k + 1) for k in range(30) if k % 6 < 5]
        faces[6:7] = [(7, 13, 14), (7, 14, 8)]
        shift = np.array([1e14, -1e14, 1e14])
        ref, moved = MeshSurface(vertices, faces), MeshSurface(vertices + shift, faces)
        uv = [(0.2, 0.11), (0, 1)]
        assert_allclose(moved.sample(6, uv)[1], ref.sample(6, uv)[1], atol=1e-13, rtol=0)
        for surface, offset in ((ref, 0), (moved, shift)):
            handle = surface.insert_face_point(6)
            surface.set_control_point(handle, [1.5, 1.5, 0.75] + np.asarray(offset))
            surface.set_control_point(7, [1, 1, 0.5] + np.asarray(offset))
        assert_allclose(moved.normal(6, *uv[0]), ref.normal(6, *uv[0]), atol=1e-13, rtol=0)
        assert_array_equal(moved.control_points, ref.control_points + shift)
        assert_array_equal(moved.point(6, *uv[0]), ref.point(6, *uv[0]) + shift)
        assert_array_equal(moved.refined().control_points, ref.refined().control_points + shift)

    def test_open_boundary_and_degenerate_geometry(self):
        s = MeshSurface([(0,0,0),(1,0,0),(1,1,0),(0,1,0)], [(0,1,2,3)])
        assert_allclose(s.point(0,0,0), [1/6,1/6,0])
        assert_allclose(s.normal(0,0,0), [0,0,1])
        self.assertTrue(s.is_creased(0,1))
        line = MeshSurface([(0,0,0),(1,0,0),(2,0,0)], [(0,1,2)])
        for uv in ((0,0),(0.21,0.4)):
            self.assertTrue(np.isfinite(line.point(0,*uv)).all())
            with self.assertRaisesRegex(ValueError,"normal"):
                line.normal(0,*uv)

    def test_reject_invalid_topology_indices_and_edits(self):
        v = np.zeros((5,3))
        for faces in ([(0,1,2),(0,1,3),(1,0,4)], [(0,1,2),(0,3,4)],
                      [(0,1,2,3),(0,1,4)], [(0,1,1)], [(0,1,5)], [(0,1,-1)],
                      [(0,1,2),(0,2,1)], [(0,1,2.1)], []):
            with self.subTest(faces=faces), self.assertRaises(ValueError):
                MeshSurface(v, faces)
        s = MeshSurface(v[:3],[(0,1,2)])
        for call in (lambda: s.point(0,0.6,0.5), lambda: s.point(-1,0,0),
                     lambda: s.normal(0,np.nan,0), lambda: s.set_control_point(7,[0,0,0]),
                     lambda: s.set_control_point(0,[0,0,np.inf]), lambda: s.set_crease(0,1,False)):
            with self.assertRaises(ValueError):
                call()
