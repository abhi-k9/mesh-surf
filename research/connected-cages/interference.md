# Finding interference in triangle shells

A [watertight mesh](shell.md) can pass through itself. Take a square bipyramid with base corners $(\pm1,\pm1,0)$ and tips $(0,0,2)$ and $(0,0,-1)$. Move the lower tip to $(1.5,0,1)$. Every edge still has two uses and each vertex has one fan. The signed volume is positive. Three triangle pairs now cross, two of them at triangles sharing a vertex. Skipping neighbors would miss both.

[Python examples](../../README.md#check-shell-interference) · [Query](../../mesh_surf/_shell_intersect.py) · [Hierarchy](../../mesh_surf/_triangle_tree.py) · [Separation filters](../../mesh_surf/_triangle_filter.py) · [Exact clipping](../../mesh_surf/_triangle_contact.py) · [Tests](../../tests/test_shell_intersections.py)

![Three contact types with the intersection in red. A segment through two interiors, a single point of contact and a polygon common to two planar triangles.](interference.png)

## Reading a result

`shell_intersections(a)` visits unordered pairs of distinct triangles across all components. An intersection confined to a vertex or edge shared by index is expected. Two triangles with the same three IDs are duplicates and produce an overlap. For `shell_intersections(a, b)`, distinct reports are independent, even if some vertex numbers or coordinates agree. Passing the same object twice selects the self query.

A `ShellContact` contains the two `faces`, the corresponding `components`, `shared_vertices` and a `kind`. Its `points` describe the entire triangle intersection in model coordinates, including any shared endpoint. The row numbers also address `sources`, `charts`, `regions` and `uv` in an assembled shell.

| Kind | Geometric condition | Returned geometry |
| --- | --- | --- |
| `crossing` | The interiors of two noncoplanar triangles meet | Segment |
| `touch` | Intersection confined to a point or to the boundary of at least one triangle | Point or segment |
| `overlap` | Coplanar intersection with positive area | Convex polygon in cyclic order, without a repeated endpoint |

Contacts are sorted by face pair. Consecutive segments can share endpoints. The report keeps each face pair separate so an editor can highlight exactly which triangles contributed.

A `clear` result requires no contacts, no `unresolved` pairs and no budget stop. Pairs with overlapping boxes involving a face flagged `degenerate_face` by the shell checker remain unresolved. Always inspect the shell's own topology issues too. A lone degenerate face has no self pair to test.

## How the search works

1. **Bound the triangles.** Sort box centers in Morton order using ten bits per axis. Build a binary hierarchy by taking pairwise unions of the original, unrounded coordinate bounds. Only the ordering uses quantization. Compare closed boxes so zero-width overlaps survive. In a self query, keep the upper triangle of the node pairs and exclude identical leaves. Batches bound the temporary frontier, even when many boxes coincide.
2. **Prove simple separations in batches.** For unrelated triangles, try directions from the centroids, face normals and in-plane edge normals. Only a strict gap between the projected intervals can discard a pair. At a shared vertex, try a plane through that vertex and verify opposite strict signs for all four outgoing rays. At an edge, opposite strict sides in any coordinate projection suffice. In every case the proposed direction can be approximate. The decision comes from testing the actual vertices with a floating-point guard. A failed separation test sends the pair to the next step.
3. **Classify the remaining pairs.** Every finite binary64 coordinate is an integer divided by a power of two. Scale all six points to a common integer grid using `as_integer_ratio`. Python integers give exact signed plane heights. For distinct planes, clip each triangle to the other plane and intersect the two resulting intervals along their common line. For coplanar triangles, clip one polygon against the three inward edge planes of the other. Retain lower-dimensional contacts. Rational interpolation preserves the intersection points until classification and comparison with the shared feature are complete.
4. **Return witnesses.** Convert the final points back to floating point. Extremely close endpoints can round to the same displayed location. Use `kind` to distinguish them. The coordinates describe the input mesh at its stored precision. There is no distance band for near misses or inference about the exact spline.

The interval approach follows the geometry in Möller's [A Fast Triangle-Triangle Intersection Test](https://doi.org/10.1080/10867651.1997.10487472). The split between fast filters and higher-precision decisions follows the principle of [adaptive geometric predicates](https://www.cs.cmu.edu/`quake/robust.html). Here the fallback uses integer and rational arithmetic from Python's standard library.

## The bowl rim

The first run on the [synchronized bowl and lid](sync.md) exposed four crossings in the 608-triangle mesh. Both faces met the sampled error target and the shell had Euler characteristic two. Splitting rim-to-rim diagonals on just the lid prevented duplicate edge IDs. A straight diagonal on the bowl could still cut through the independently sampled lid near the rim.

The tessellator now evaluates each unpaired diagonal between seam vertices on **both** surfaces. The synchronized segments and their 40 rim vertices stay fixed in the coarse example. Three new interior vertices add six triangles. A triangular rim with all three edges protected gets a centroid on each surface. The existing depth and triangle budgets apply. This fixes the observed case, while other trims still need an interference check.

| Chord tolerance | Triangles | Overlapping box pairs | Exact tests | Unexpected contacts |
| ---: | ---: | ---: | ---: | ---: |
| 0.008 | 614 | 8,684 | 135 | 0 |
| 0.002 | 3,202 | 51,534 | 375 | 0 |
| 0.0005 | 18,522 | 356,741 | 944 | 0 |
| 0.000125 | 110,474 | 2,760,716 | 2,262 | 0 |

The audit uses `max_pairs=8_000_000`. The default budget of two million stops early on the finest bowl. A partial report preserves contacts found so far and sets `truncated`. Rerun with a larger limit to complete the search.

## Independent checks and cost

The [audit](interference.py) generates two sets of 97 and 83 proper triangles with independent vertex IDs. It compares all pairs within the first set and between sets, first in 3D and then on the tilted plane $z=x-2y$. A separate integer separating-axis calculation uses both face normals, the nine cross products of edge pairs and six in-plane edge normals. The small integer coordinates keep all projections within 64 bits. This calculation bypasses the hierarchy, floating-point filters and clipping code.

| Arrangement | Pairs | Separate | Touch | Crossing | Overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spatial, one set | 4,656 | 3,121 | 68 | 1,467 | 0 |
| Spatial, two sets | 8,051 | 5,619 | 111 | 2,321 | 0 |
| Planar, one set | 4,656 | 1,756 | 187 | 0 | 2,713 |
| Planar, two sets | 8,051 | 2,469 | 291 | 0 | 5,291 |

All 25,414 classifications agreed. Tests also exercise a one-bit change in plane height, coordinates scaled by $10^{-170}$ and $10^{170}$, unequal tree depths, indexed neighbors and exact budget boundaries.

On a regular torus every candidate was excluded by the floating-point filters. Median elapsed time includes hierarchy construction and traversal, over three self queries on Python 3.12.14, NumPy 2.3.5 and one OpenBLAS thread.

| Triangles | Overlapping box pairs | Median time |
| ---: | ---: | ---: |
| 288 | 1,967 | 4.55 ms |
| 4,608 | 29,901 | 65.78 ms |
| 18,432 | 119,029 | 271.07 ms |
| 73,728 | 473,233 | 973.16 ms |

The hierarchy takes linear space. Dense overlap can still produce quadratic work and a large contact list. The torus timings represent a clean mesh. Exact clipping on many coincident faces is more expensive.

## Next step

Classify containment and cavities after topology and interference checks. Two nested closed boundaries can be completely disjoint. Build a containment tree, orient cavity boundaries according to nesting depth and report net material volume. Test disjoint bodies, a hollow body, an island inside a cavity and a body passing through a torus hole. Leave touching, intersecting or unresolved boundaries unclassified.

## Reproduce

Run at the repository root with the package installed. Only the figure needs Matplotlib.

```sh
OPENBLAS_NUM_THREADS=1 python -W error -m unittest discover -s tests
OPENBLAS_NUM_THREADS=1 python -W error research/connected-cages/interference.py --audit
python research/connected-cages/interference.py --figure research/connected-cages/interference.png
```
