# Evaluating a trimmed spline and meshing its boundary

[API example](../../README.md#evaluate-and-tessellate-a-trim) · [Domain queries](../../mesh_surf/_trim.py) · [Triangulation](../../mesh_surf/_triangulate.py) · [Refinement](../../mesh_surf/_tessellate.py) · [Tests](../../tests/test_trim.py) · [Reproduction script](trim.py)

A cut changes which parameter addresses are visible. For a selection of [surface regions](regions.md) with closed chart pieces $D_j$, the retained set is $D=\bigcup_j D_j$. For every $x\in D$ the surface still evaluates as

$$
S(x)=\sum_i \frac{w_i N_i(x)}{\sum_k w_k N_k(x)}P_i.
$$

The same controls influence an address before and after trimming. Nonnegative weights, the local control hull and all defined one-sided derivatives carry over from the source evaluator. A trim adds no knot or control. A boundary normal is the oriented normal of the source sheet at the requested chart and knot side. A trim cannot regularize a singular parameterization.

![A circular hole in a flat four-chart mesh with shared seam vertices in gold, a triangulated quadratic surface with a hole, and local refinement concentrated around a small edited control.](trim.png)

The left plot colors the four charts of a unit square in model coordinates. At the eight gold sites, each pair of UV addresses uses one vertex index. The middle and right plots show triangles in UV shaded by mean vertex height, with an independent color range for each surface. The rightmost surface has a single localized handle displacement. All three plots use the returned triangles.

## Membership and edits

`TrimmedSurface(surface, report, keep=...)` takes one or more indices from a successful partition. An unresolved search can leave a plausible but incomplete set of faces. The view rejects any report with issues. Even a report without issues can miss components.

`contains` applies an even–odd test across the shell and holes of each selected chart piece, with a separate incidence test that includes the edges. It batches sites in bounded blocks. `on_boundary` tests just the assembled boundary spans, so walking through a smooth internal seam does not trigger a hit. Both queries visit equivalent addresses along mesh edges and around a vertex fan. An uncut crease has two one-sided normals and interior membership. On a cut, both neighbors own the boundary. Select a region from an interior site when a unique answer matters.

Graph construction records a small revision token for each operand. Each successful change of geometry or basis invalidates the old token, including shape-preserving insertion. This catches a moved cutter even when the old intersection graph had no edges. It also lets a temporary cutter leave memory without a live view holding its control net. Pass the original object on the requested graph side when partitioning. Rebuild the graph, regions and trim after edits. Previously generated `TrimMesh` objects are independent snapshots.

## From chart pieces to indexed triangles

1. **Preserve the polygon.** Use native UV samples, rescaled into a local unit box for orientation tests. Open clockwise holes onto the counterclockwise shell in order of their leftmost sites. A bridge must enter both interior sectors and avoid every remaining boundary. Traverse it in both directions. A hole touching the current walk can splice at its shared vertex. See Eberly, [*Triangulation by Ear Clipping*](https://www.geometrictools.com/Documentation/TriangulationByEarClipping.pdf), for the underlying polygon construction.
2. **Clip ears.** Prefer a large area relative to the sum of squared side lengths. Reject an ear containing any other vertex, including on its proposed diagonal. This preserves intermediate collinear samples, which can be necessary on the adjacent chart. Check the signed area against the original shell and holes. This implementation uses floating-point predicates and can decline a numerically ambiguous triangulation. The vertex scans can take quadratic time.
3. **Share indices by topology.** During partitioning, record each pair of endpoints joined by an uncut seam interval. Take the transitive closure of these identifications within each selected region. The two sides of a slit in a cylinder remain separate, as do disconnected sheets occupying the same model position. Selecting both banks of a cut keeps two faces and their common boundary. Store chart and region per triangle and native UV per corner. Normals can then be evaluated separately on either side of a crease.
4. **Measure model error.** Compare the spline with the linear interpolant through the three stored vertices at corners, edge midpoints and the centroid. Measure both in the [local spline frame](tessellation_precision.md) to keep small differences at large world coordinates. Also check the corners and centers of the underlying spline cells, including local knot spans and the smaller boxes around nested detail edits. Use a triangle's bounding box followed by a barycentric test to include only retained sites. In the right plot, all initial edge midpoints and centroids have zero displacement. The cell probes find a displacement of $2/9$. With the default tolerance the final 1,114 triangles have a maximum sampled residual of 0.000978.
5. **Refine together.** Mark each edge whose midpoint exceeds the tolerance. An interior failure in a triangle with no marked edge marks all three. Take the union of requests by unordered vertex pair, then split every incident triangle in the same pass. One, two and three marked sides produce two, three and four children respectively. With two marks, choose the shorter diagonal of the remaining quadrilateral using the linear model triangle. Round the new spline position to world coordinates and check the resulting vertex against every incident address. Its UV on each side is the corresponding parameter midpoint.
6. **Stop explicitly.** The algorithm returns the last complete pass if the next one exceeds a depth or triangle budget or a stored vertex misses the tolerance. Inspect `truncated`, `reason`, `max_error` and `max_vertex_error`. A `position_precision` failure persists through further splits because they preserve the vertex. Insufficient room for even the initial triangulation is an error. Each interior edge must occur twice with opposite directions. The remaining oriented edges give `boundary_edges`. In the four-chart example there are 40 vertices, 40 triangles and 40 boundary edges. Their total length 5.8188611 agrees with the sampled outline, including the hole.

With `bounded=True`, the [full-triangle check](tessellation_bounds.md) adds a derivative enclosure to step 4. A triangle whose bound exceeds the tolerance also requests refinement in step 5. The local frame, shared indices, conformity rules and budgets are unchanged. Inspect `error_bound` alongside the sampled `max_error`. A `bound_precision` stop means the numerical margin cannot fit even with further refinement.

## A check with a known maximum

The middle example uses $S(p)=(p_x,p_y,\|p-c\|^2-r^2)$ with $c=(0.47,0.54)$ and $r=0.26$. Keep the exterior of the intersection with the horizontal plane at zero. Fix the graph chord tolerance at 0.002 throughout. This separates tessellation error on the retained polygons from error in the polygonal approximation of the circle.

For a triangle with UV circumcenter $o$ and circumradius $R$, the vertical difference between the linear interpolant and the quadratic is $R^2-\|p-o\|^2$. Both expressions have the same quadratic part and agree at the three vertices. The other two coordinates interpolate exactly. For an acute triangle the maximum is $R^2$ at $o$. Otherwise it occurs at the midpoint of the longest edge of length $L$ and equals $L^2/4$. This gives an independent maximum over every triangle. For this quadratic the longest-edge sample alone detects at least three quarters of the maximum because the largest angle of an acute triangle is at least 60°.

| Target in model units | Triangles | Largest sampled error | Analytic maximum | Median time (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 0.02 | 155 | 0.01944957 | 0.01944957 | 4.27 |
| 0.005 | 487 | 0.00486239 | 0.00486239 | 7.05 |
| 0.00125 | 1,611 | 0.00122503 | 0.00123843 | 13.34 |
| 0.0003125 | 6,422 | 0.00030626 | 0.00030961 | 34.98 |

These medians cover five calls to `tessellate` on an existing view with Python 3.12, NumPy 2.3.5 and one OpenBLAS thread. Timings depend on machine load. The last two rows show why a sampled residual is only an estimate. A general rational surface can have larger undetected excursions, especially near compact edits, strongly unequal weights and narrow knot spans. The algorithm does not constrain every internal knot line, guarantee triangle quality or certify absence of folds.

## Join two trims

The [paired boundary study](sync.md) uses the graph to synchronize two different splines along their shared cut. It measures vertex and interior separation separately and checks how the two triangle meshes meet along a common rim.

## Reproduce

Run at the repository root with the package installed. Matplotlib is needed only to render the figure.

```sh
OPENBLAS_NUM_THREADS=1 python -W error -m unittest discover -s tests
OPENBLAS_NUM_THREADS=1 python -W error research/connected-cages/trim.py --audit
OPENBLAS_NUM_THREADS=1 python research/connected-cages/trim.py --figure research/connected-cages/trim.png
```
