# Synchronizing a cut on two different splines

[API example](../../README.md#synchronize-two-trim-boundaries) · [Paired sampling](../../mesh_surf/_paired.py) · [Mesh assembly](../../mesh_surf/_sync.py) · [Tests](../../tests/test_sync.py) · [Reproduction script](sync.py)

Two splines can meet exactly along a straight line and still produce different positions when their trim coordinates are interpolated. Take a plane with $x=u$ and a perpendicular rational wall with two columns of weights 1 and 3. Its position along the intersection is $x=3s/(1+2s)$. The same physical midpoint has $u=0.5$ on the plane and $s=0.25$ on the wall.

![The same point occurs at different native parameters. A plot of maximum gap along the cut shows the synchronized samples below the target. A lifted lid shows the correspondence between the two sets of rim vertices.](sync.png)

The middle plot shows an independent maximum for each segment of that line, before and after synchronization. The right plot uses a different pair of surfaces. A lid has been lifted off a quadratic bowl for clarity. Each pair of gold points along the rim refers to the same vertex in the returned meshes.

## What the two tolerances measure

Consider an interval of a traced [intersection graph](graph.md). Let $A(t)$ and $B(t)$ be the two evaluated positions obtained by interpolating the corresponding UV coordinates linearly on each face. Take the endpoint averages $P_i=(A(i)+B(i))/2$ for $i=0,1$. The common straight segment is $L(t)=(1-t)P_0+tP_1$. At $t=0,1/4,1/2,3/4,1$ check

$$
g(t)=\|A(t)-B(t)\|,\qquad
e(t)=\max\big(\|A(t)-L(t)\|,\|B(t)-L(t)\|\big).
$$

`gap_tolerance` limits $g$ and `chord_tolerance` limits $e$, both in model units. The second tolerance also applies to the [interior mesh probes](trim.md). Passing `bounded=True` requires a [full-triangle bound](tessellation_bounds.md) on each mesh and [bounds on both $g$ and $e$](seam_bounds.md) over each shared chord. The seam's `vertex_gap` is the largest separation of the original evaluated endpoints before sharing the average. `max_gap` includes interior samples. After welding, looking only at the output vertices would always give zero separation.

The [shared coordinate frame](contact_precision.md) keeps the gap and chord checks local. Before committing the mesh, round the common endpoints to world XYZ, translate those endpoints back and repeat the chord check. Each endpoint must also be within both tolerances of each incident trace.

Interpolated UVs are a correspondence inherited from the graph. A gap here measures disagreement under that correspondence. It can be positive even when the two traces cover the same set of model points. It depends on the parameter correspondence. Use `gap_bound` for the numerical separation bound and `chord_bound` for the deviation of either trace from its shared straight edge. The [fixed-edge check](seam_bounds.md#checking-the-face-beside-a-fixed-edge) can tighten adjacent triangle bounds without adding seam vertices.

## Pairing and refinement

1. **Identify an edge.** Each directed boundary segment retains a graph edge and a chord index through chart changes, face walks and reversal. Require two current views of the same graph, one per distinct operand. Match the graph edges present on both selections. For each such edge, expect one copy of each chord and one traversal direction per side. Two selected banks on the same face would be ambiguous. Other boundaries stay free.
2. **Keep graph nodes fixed.** When separate traces reach the same crease node, the graph builder expresses the existing node in the incoming chart pair. It verifies both parameter addresses and the model-space residual. This handles a case in the mixed-cage test where independent traces ended about $1.1\times10^{-12}$ apart in a unit chart. The difference exceeded the polygon vertex matching margin. Nearby unrelated cuts retain their own identities.
3. **Correct a new sample.** When a chord fails an interior check, begin with the midpoint of each UV segment. Solve the three position equations $S_1(u,v)-S_2(s,t)=0$ and one transverse plane equation

   $$
   (P_1-P_0)\cdot\left(\frac{S_1+S_2}{2}-\frac{P_0+P_1}{2}\right)=0.
   $$

   The existing [tracing corrector](../../mesh_surf/_continuation.py) scales its columns by tangent lengths. Require a regular solution with tangent aligned to the chord up to sign, forward progress along both UV intervals and a correction local to the interval. The inserted site belongs to both operands. A failed correction or exhausted budget withholds the pair.
4. **Rebuild the selected domains.** A corrected site can leave the old straight UV chord. Repartition both surfaces with the refined graph. Match regions by chart membership and directed boundary incidences, preserving the original region indices. Recheck the selected banks using their actual chart representations, including cuts along a seam. At a junction, require a one-to-one partner for every welded vertex.
5. **Share only the requested geometry.** Assign the common endpoint positions and protect the paired segments from independent subdivision. Continue adaptive interior refinement. If a triangle has three protected edges, sample the centroid to avoid producing the same triangle on both sides. Two disks can independently choose the same interior diagonal between rim vertices. That would give the diagonal four incident triangles after indexing. On both faces, subdivide every unpaired chord between seam vertices. Dividing it on just one face can leave a diagonal that crosses the other side, as seen in the [bowl interference check](interference.md#the-bowl-rim). Only the seam indices are common. Each face keeps its own triangles, charts, UVs, region labels and winding.

The paired meshes are read-only snapshots. Use `report.views` to evaluate the refined polygons. Rebuilding the graph and trim selections after an edit is still necessary. Repeating a synchronization on the original inputs leaves their polygons unchanged.

## Independent check for the weighted wall

For weight ratio $k>0$ the wall coordinate is $f(s)=ks/(1+(k-1)s)$. Within one chord, the plane coordinate is affine in $s$ with slope $m=(u_1-u_0)/(s_1-s_0)$. For $k\ne1$ and $m>0$, the only possible interior extremum of $f(s)-u(s)$ occurs at

$$
s_* = \frac{\sqrt{k/m}-1}{k-1}.
$$

Clamp this point to the interval and check it along with both endpoints. The table compares that calculation for $k=3$ with the probes. The same initial graph of 11 segments and `chord_tolerance=0.005` for the meshes are used throughout.

| Gap target | Segments | Vertex gap | Sampled maximum | Analytic maximum | Median time (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.005 | 11 | 2.38e−14 | 0.004529585 | 0.004536125 | 8.31 |
| 0.001 | 23 | 8.85e−10 | 0.000979511 | 0.000979751 | 25.44 |
| 0.00025 | 43 | 2.08e−10 | 0.000249913 | 0.000249930 | 48.09 |
| 0.0001 | 72 | 8.68e−11 | 0.000088075 | 0.000088078 | 77.51 |
| 0.000025 | 144 | 2.19e−11 | 0.000022162 | 0.000022163 | 164.94 |

The medians cover three synchronizations including both tessellations, excluding initial tracing and partitioning, with Python 3.12, NumPy 2.3.5 and one OpenBLAS thread. Timings vary with hardware and load. The initial vertex gap of about $2.4\times10^{-14}$ hides a much larger interior discrepancy. All five measured targets passed the independent calculation on this example. The last few digits show the limitation of sampled tests.

The audit also checks six weight ratios from 0.35 to 5 in both operand orders. Sampling 257 points per final chord at a target of 0.0003 gave a largest observed gap of 0.000298641. The bowl and lid share 40 rim vertices. After reversing the lid's triangle order, every directed edge occurs once with one reverse copy, and the Euler characteristic is $309-921+614=2$.

## Interpreting failures

Invalid numeric options, stale views, self queries and incompatible graph inputs raise an exception. A synchronization issue returns both meshes as `None`. Inspect the first issue's `reason` and, where available, its `edge`, `chord`, `gap`, `gap_bound` and `error`. The measured `gap` can meet the tolerance while `gap_bound` still requires refinement. Chords are numbered in graph order at the current refinement pass.

| Reason | What to inspect |
| --- | --- |
| `no_shared_edge`, `ambiguous_bank` | Select regions sharing a complete edge, with one bank per surface. |
| `vertex_gap`, `correction`, `boundary_gap`, `junction_gap` | Check the paired sites, tangent conditioning and tracing tolerance. Retrace more finely if needed. |
| `position_precision` | A rounded seam fails the endpoint or chord test, or a stored vertex fails the [mesh check](tessellation_precision.md). In the latter case `edge` is `None` and `error` is the largest corner residual. Use a local model origin or review the output tolerance. |
| `bound_precision` | A retained endpoint or the model scale leaves too little margin for a numerical bound. Inspect `gap_bound` on a paired chord or `error` for a face mesh and review the tolerance. |
| `depth_limit`, `segment_limit`, `mesh_limit` | Check the reported residuals and available refinement budget. For an incomplete bounded mesh, `error` reports its maximum upper bound when available. |
| `partition`, `topology`, `boundary`, `disconnected`, `junction`, `triangulation` | Inspect the topology and UV precision. A refined polygon or correspondence could not be validated. |

## Next step

Use [shell assembly and validation](shell.md) on the synchronized pair to solve winding across the whole mesh and find remaining free boundaries. The figure-eight example shows how two loops can meet at one nonmanifold vertex even when the edge counts look correct.

## Reproduce

Run at the repository root with the package installed. Only the figure requires Matplotlib.

```sh
OPENBLAS_NUM_THREADS=1 python -W error -m unittest discover -s tests
OPENBLAS_NUM_THREADS=1 python -W error research/connected-cages/sync.py --audit
OPENBLAS_NUM_THREADS=1 python research/connected-cages/sync.py --figure research/connected-cages/sync.png
```
