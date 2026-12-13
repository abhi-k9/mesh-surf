# Closest points on trimmed rational splines

For picking, the [closest triangle](queries.md) identifies a source and supplies a plausible UV. For measuring a gap to a curved face, a small distance error can hide a large error in where that gap occurs. `project_trimmed` minimizes distance on the original cage or panel and returns the native coordinates, position and solver diagnostics. A [trimmed view](trim.md) is enough to run the search. A solid query is optional.

[Example](../../README.md#project-points-onto-trimmed-splines) · [Search](../../mesh_surf/_project_trim.py) · [UV domains](../../mesh_surf/_projection_domain.py) · [Solver](../../mesh_surf/_closest_step.py) · [Tests](../../tests/test_project_trim.py) · [Audit](projection.py)

![A point with two possible projections on a cubic section and a comparison of native position errors before and after projection on a capped bowl](projection.png)

The left panel shows the section at $y=0.54$. From the query $(0.96,0.54,0.38)$, both marked segments meet the curve orthogonally. One is about 0.584 units long and the other only 0.0369. The right panel shows a separate test with a known closest point on a quadratic bowl. The vertical scale is logarithmic.

## Search the retained surface

1. Triangulate each selected polygon in its native parameter domain. Strictly convex rings use alternating ears to avoid a fan of long triangles with overlapping spatial boxes. Other rings use the [trim triangulator](../../mesh_surf/_triangulate.py), including its hole bridges. Clip the UV triangles at cell boundaries so a derivative at a repeated knot can be evaluated from the appropriate side.
2. Use the existing [spatial bounds](../../mesh_surf/_spatial.py) of the rational spline, including the active local edits. When many triangles meet a cell, restrict its control nets to their UV bounding rectangles. The distance to a spatial box gives a numerical lower bound. The closest previously found point and actual evaluations at corners and centroids provide upper bounds. Discard candidates whose lower bound exceeds the current upper bound. Each work batch holds at most 8,192 query and triangle pairs before adding extra starts.
3. For each surviving triangle, start at the best of its three corners and centroid. Include a separate centroid start when a corner wins. An optional `SolidQuery` adds the interpolated UV on the matching source, region and chart. It cannot exclude another face. The caller must keep the views in assembly order and supply the original query points. The address checks alone cannot detect a different model with the same IDs and domains.
4. Compare distances after refining the candidates. For equal floating-point distances prefer a locally converged candidate, then preserve search order. Use the chart and region of the winning face. At an edge or corner, check the feasible correction in incident triangles and across the cage's chart transitions, including both banks of creases. A constraint introduced by triangulation alone must not make a point appear stationary.

The default search spends more starts where tangents can turn sharply. If an interval box for either partial can contain two directions at least 90 degrees apart, quarter the cell and repeat, stopping after three splits along a path. For an interval $[a_i,b_i]$ in each component, the minimum possible dot product is $\sum_i\min(a_i^2,a_i b_i,b_i^2)$. This is a heuristic for finding competing solutions. A fixed `depth` overrides it with zero to four uniform splits per native cell. All subdivisions are temporary. The control mesh, trim polygons and basis functions stay unchanged.

## Constrained Newton step

For position $S(u,v)$ and query $p$, let $r=S-p$ and let $J$ contain both tangent vectors as columns. In coordinates scaled by the cell widths, the objective and its first two derivatives are

$$
f=\tfrac12 r^T r,\qquad
g=J^T r,\qquad
H_{ij}=(J^T J)_{ij}+r^T S_{ij}.
$$

Minimize $g^T d+\tfrac12 d^T H d$ subject to the updated UV staying in its closed triangle. Use the stationary point if it is feasible. Otherwise minimize the quadratic on each of the three segments, clamp to its endpoints and compare the values. Along a straight UV edge the corresponding XYZ curve can be curved. Each trial evaluates the original spline, including rational weights and detail handles. If the Hessian fails the positive definiteness check, use the Gauss–Newton matrix $J^T J$. Backtrack on the feasible segment if the distance increases beyond evaluation noise.

The reported `residual` is the length $\lVert Jd_{\rm GN}\rVert$ for the constrained linearized problem. At a trim minimum the unconstrained gradient can point out of the allowed region, so requiring both derivatives of the objective to vanish would reject valid answers. If the tangent frame loses numerical rank, the solver reports an infinite residual unless the actual distance is already within tolerance. A zero iteration budget evaluates starts and their residuals. A stalled or exhausted solve can return a useful estimate with `converged=False`.

**Convergence measures local stationarity.** It provides no proof that the result is a minimum or that a closer point is absent elsewhere. The solver returns unsigned distances. The sign from `query_solid` refers to the triangulated solid and can differ near a curved face.

## Bowl with an analytic closest point

Reuse the [512 exterior probes](queries.md#how-accurate-is-the-source-uv) at a distance of 0.025 on outward normal rays. Compare the positions obtained from the interpolated UVs with the refined spline positions. Both errors are maximum Euclidean distances from the known closest sites, in model units. Projection used `tolerance=1e-12`. Each winning solve took at most five accepted steps.

| Chord tolerance | Shell triangles | Initial position error | Refined position error | Distance error | 512 projections |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.008 | 614 | 0.013157 | 9.23e-13 | 3.19e-16 | 183 ms |
| 0.004 | 1,624 | 0.002988 | 8.89e-13 | 3.33e-16 | 253 ms |
| 0.002 | 3,202 | 0.005814 | 9.23e-13 | 2.95e-16 | 258 ms |
| 0.001 | 8,836 | 0.001570 | 9.38e-13 | 3.33e-16 | 379 ms |
| 0.0005 | 18,522 | 0.002956 | 9.32e-13 | 3.05e-16 | 384 ms |

Timings are medians of three calls on Python 3.12.14 with NumPy 2.3.5, including the UV search setup and all output fields. Shell assembly, classification and the initial mesh query are excluded. The triangle counts describe the seed meshes. Projection cost also depends on the number of trim segments, native cells, charts, starts and iterations.

## Boundaries and competing minima

For a plane with a circular hole of radius 0.32, place 256 probes at radius 0.18 and height 0.04. All projected onto the retained boundary. The first reference checks every chord of the stored hole. The second uses the exact circle and distance $\sqrt{0.14^2+0.04^2}$.

| Trace tolerance | Edges | Max distance error against polygon | Max distance error against circle |
| ---: | ---: | ---: | ---: |
| 0.002 | 32 | 2.22e-16 | 0.001570 |
| 0.0005 | 63 | 2.22e-16 | 0.000389 |
| 0.000125 | 126 | 1.67e-16 | 0.000097 |

The exact spline is restricted to the stored UV polygons. Tighten the trace or synchronization tolerance to improve the approximation of an intended curved cut.

For a harder test, take $S(u,v)=(u,v,z(u))$ over the unit square. The cubic uses $z=16(u-0.15)(u-0.5)(u-0.85)$. The quintic uses $z=256(u-0.07)(u-0.25)(u-0.48)(u-0.74)(u-0.94)$. For each of 512 queries per surface, $v=p_y$. Enumerate the two endpoints and all real roots in the unit interval of $(u-p_x)+(z-p_z)z'=0$ using a power-basis polynomial calculation independent of the spline solver.

A miss means the absolute distance error exceeded $10^{-9}$. The last column counts misses where the local convergence test passed.

| Search | Cubic misses | Quintic misses | Locally converged misses across both |
| --- | ---: | ---: | ---: |
| Fixed depth 0 | 106 | 271 | 246 |
| Fixed depth 1 | 37 | 162 | 140 |
| Fixed depth 2 | 0 | 36 | 2 |
| Adaptive default | 0 | 0 | 0 |

The maximum distance discrepancy for the default search was below $3\times10^{-14}$ across these cases. More oscillations, tightly spaced minima or poor parameter conditioning can defeat the heuristic. The tests also check a rational cylinder, a nonuniform repeated knot, weighted G² charts, edited creases, rank loss, region ownership and a stationary point on one chart with a descent direction on its neighbor.

## Next step

Bound how much a closer solution could improve the answer. Maintain a queue of unexamined trimmed cells ordered by their lower distance bounds and compare the smallest bound with the best feasible distance. Refine ambiguous cells under an explicit work budget. Return the remaining gap and a reason when the budget or numerical precision prevents resolution. Assess enclosure rounding separately before claiming a certified tolerance.

## Reproduce

Run from the repository root with the package installed. Only the figure needs Matplotlib.

```sh
OPENBLAS_NUM_THREADS=1 python -W error -m unittest discover -s tests
OPENBLAS_NUM_THREADS=1 python -W error research/connected-cages/projection.py --audit
python research/connected-cages/projection.py --figure research/connected-cages/projection.png
```
