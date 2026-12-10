# mesh-surf

A Python and NumPy surface kernel for editing an approximating control cage made of triangles and quads. It evaluates the Catmull–Clark limit surface directly. Regular quad regions are uniform bicubic B-splines. A triangle can meet a quad along a smooth join or a sharp crease.

## Try a folded sheet

Install from the repository root with `python -m pip install .` (Python 3.10+).

```python
import numpy as np
from mesh_surf import MeshSurface

surface = MeshSurface(
    vertices=[(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0.8)],
    faces=[(0, 1, 2, 3), (1, 4, 2)],
)

# The quad and triangle share the edge from vertex 1 to vertex 2.
quad_side = (0, 1.0, 0.5)
tri_side = (1, 0.0, 0.5)
np.testing.assert_allclose(surface.normal(*quad_side), surface.normal(*tri_side), atol=1e-13)

surface.set_crease(1, 2)
np.testing.assert_allclose(surface.point(*quad_side), surface.point(*tri_side), atol=1e-13)
print(surface.normal(*quad_side))  # [0. 0. 1.]
print(surface.normal(*tri_side))   # approximately [-0.625, 0, 0.781]

# Insertion adds a control handle at its existing subdivision coefficient.
uv = [(0.25, 0.25), (0.5, 0.5), (0.75, 0.75)]
before, normals_before = surface.sample(0, uv)
handle = surface.insert_face_point(0)
after, normals_after = surface.sample(0, uv)
np.testing.assert_array_equal(after, before)
np.testing.assert_array_equal(normals_after, normals_before)

surface.set_control_point(handle, surface.control_points[handle] + [0, 0, 0.3])
edited, _ = surface.sample(0, uv)
print(edited[:, 2] - before[:, 2])  # local displacement after moving the handle
```

## Coordinates and editing

| Operation | Behavior |
| --- | --- |
| `point(face, u, v)`, `normal(face, u, v)` | Return a 3D position or oriented unit normal. Quad corners follow (0,0), (1,0), (1,1), (0,1). Triangle barycentric weights follow (1−u−v, u, v). |
| `sample(face, uv)` | Evaluate an array of shape (n, 2). Returns positions and unit normals as two arrays of shape (n, 3). |
| `set_control_point(id, xyz)` | Move a base vertex or inserted control to an absolute position. `control_points` returns a snapshot indexed by ID. |
| `insert_face_point(face)` | Activate a finer control at the face centroid of the base cage. |
| `insert_edge_point(a, b)` | Activate the shared subdivision edge point. Its position depends on adjacent faces for smooth edges and is the midpoint for sharp edges. |
| `set_crease(a, b, sharp=True)` | Select a sharp edge. Pass `False` to restore a smooth interior join. The constructor also accepts `creases=[(a, b), ...]`. |
| `refined()` | Materialize one full subdivision step as an independent, editable all-quad cage. It includes existing handle displacements and propagates sharp edges. |

Insertion activates one coefficient of the next subdivision level. Its initial displacement is zero, so its entire surface and normals are preserved. Moving it applies a local displacement with the support of that finer basis function. Later edits to the coarse cage carry the displacement along. Repeating an insertion returns the same ID. The original face IDs and parameter coordinates stay valid.

Insertion sites are cage edges and face centers. For finer placement, call `refined()` and insert on the resulting cage. To address the same location across a refinement, use a corner chart. In `surface.point(f, s, t, corner=i)` the unit square runs from vertex *i* through its outgoing edge midpoint, the face center and its incoming edge midpoint. This equals `surface.refined().point(surface.child_face(f, i), s, t)` to floating-point precision. The same chart convention applies to normals and batch sampling.

## Continuity and input

- Use consistently wound manifold faces, with one connected fan per vertex and at most two faces per edge. Open boundaries and disconnected components are supported.
- Smooth regular regions are C². An ordinary smooth extraordinary vertex has a common tangent plane under the usual nondegeneracy conditions. The face coordinates can be singular there. The evaluator uses the subdivision limit for its position and a characteristic tangent plane for its normal.
- A crease preserves a common position and admits a separate normal on each side. Select the face on the desired side. Boundary edges use the cubic crease rule. A vertex with two sharp incident edges follows that curve. Three or more sharp edges pin the vertex. An isolated sharp edge tapers at its interior endpoint.
- The first version has fixed cubic subdivision rules. Surface quality depends on the placement of cage vertices, especially at high-valence crease junctions. A collapsed tangent plane raises `ValueError` when a normal is requested. Positions can still be evaluated on degenerate geometry.

## Evaluation costs

The first query builds one quad level in linear time in the cage size. Regular regions then use a cached 4×4 control net with analytic basis derivatives. Near extraordinary vertices, evaluation follows the requested child and subdivides its local one-ring. Exact vertex queries use the local subdivision matrix. Evaluation depth depends on parameter distance from an extraordinary vertex. Batch queries group samples by patch for NumPy evaluation.

Cage position edits reuse the connectivity and subdivision masks. They invalidate geometric patch caches, and the next query refreshes the first level. Inserting a handle alone leaves those caches valid.

Run the tests from the repository root with `python -m unittest discover -s tests -v`.

The construction follows Catmull and Clark’s subdivision rules and uses the subdivision-invariance principle for both evaluation and control insertion. [Catmull & Clark, 1978](https://doi.org/10.1016/0010-4485(78)90110-0) · [Stam, 1998](https://doi.org/10.1145/280814.280945)
