# Containment, cavities and net material volume

A [closed, oriented shell](shell.md) can have several components. A [contact check](interference.md) can establish that their surfaces are disjoint. The question that remains is which boundaries enclose material and which enclose a void. `classify_solid` answers this for an even–odd fill of the stored triangles.

[Python example](../../README.md#classify-solids-and-cavities) · [Classification](../../mesh_surf/_solid.py) · [Containment rays](../../mesh_surf/_containment.py) · [Regression tests](../../tests/test_solid.py) · [Numerical audit](solid.py)

![Cross sections of a hollow cube with a material island, and a torus with a cavity in its tube and a separate solid post through its central opening](solid.png)

These are sections through the classified triangles. Colors distinguish material bodies. On the left, arrows point out of material. The outer cube encloses 1,000 cubic units. Its immediate cavity removes 216, leaving 784. An island inside the cavity adds another 8, giving **792** in total. On the right, the post passes through the central opening and the small void lies inside the tube. The two green disks belong to one torus.

## Model and contract

The input is a `ShellReport` from `check_shell` or `assemble_shell`. Each connected component initially has positive volume and outward winding if it passed the local checks. Classification follows one modeling convention. Starting in empty space, crossing a boundary changes material to empty space or vice versa. Classify independent nested parts separately if the inner part should occupy the same space as its parent.

| Depth | Role | Normal direction | Volume contribution |
| ---: | --- | --- | --- |
| 0 | Outer boundary | Into the exterior | Add |
| 1 | Cavity | Into the void | Subtract |
| 2 | Island | Out of the island | Add |
| 3 | Cavity inside the island | Into that cavity | Subtract |

Each even-depth boundary starts a `SolidBody`. Only its immediate children subtract from that body's volume. The `boundaries` tuple is indexed by original component ID. Follow `parent` toward the root, or `children` inward. Parents can occur after their children in the input.

`solid.flipped` marks the triangle rows reversed relative to the **checked shell**. Reversing the same three UV corners preserves the address of every triangle vertex. `solid.vertices` uses the original coordinates. The shell and its independently positive component volumes stay unchanged. `solid.shell.flipped ^ solid.flipped` gives the cumulative reversal relative to the input triangle rows.

## Establishing containment

1. Require a watertight shell, then run the complete self-interference query. Touching, coincident and crossing components would make a strict nesting decision unsafe. Reuse the query's triangle hierarchy and component labels.
2. Enclosure requires strict containment of the six coordinate extrema. A connected boundary disjoint from a second closed boundary lies entirely on one side of it. Test one **vertex** of the first component against the second. An average point could lie in the central hole of a torus or across a concavity.
3. Send a ray in the positive Z direction. Traverse only triangle boxes that the ray can hit. Count $+1$ on an upward-facing exit and $-1$ on a downward-facing entry. The outward winding of the checked shell gives a sum of one inside and zero outside. A ray through two sides of a tube can enter and leave without enclosing its starting point.
4. All true containers of one boundary form an ancestor chain. The innermost has the largest minimum X because its box must fit strictly inside each ancestor's box. Try candidates in that order and stop at the first inside result. A false candidate such as the torus surrounding the post fails the ray test. Resolve components in increasing minimum X so the chosen parent's depth is already known.

The traversal has no recursion over the nesting depth. A box test alone never assigns a parent. Many overlapping boxes or a ray along a dense stack can still generate substantial work.

### Rays through edges and vertices

A ray through a shared triangle diagonal should count exactly one exit. Perturb the origin symbolically to $(x+t,y+t^2,z)$ for infinitesimal positive $t$. For a projected edge $a\to b$ with direction $(d_x,d_y)$, the signed area test is

$$
\operatorname{orient}(a,b,p) - d_y t + d_x t^2.
$$

Take the sign of the first nonzero coefficient. The box traversal uses the matching lower-inclusive, upper-exclusive convention in X and Y. Ignore triangles parallel to the ray. For a projected hit, the vertical displacement is $n\cdot(a-p)/n_z$ with $n$ the oriented face normal. Its sign needs no division. The earlier contact check ensures the probe is off every other surface.

The [integer conversion](../../mesh_surf/_dyadic.py) uses the power-of-two denominators of the stored binary64 coordinates. This makes the orientation signs exact at the supplied mesh precision. There is no finite offset to tune to model size. The tie-breaking principle is related to Edelsbrunner and Mücke's [Simulation of Simplicity](https://doi.org/10.1145/77635.77639).

## Thin walls

For oriented triangles $(a,b,c)$ the signed enclosed volume is

$$
V = \frac{1}{6}\sum a\cdot(b\times c).
$$

The sum uses blocks of at most 8,192 faces. If the block's coordinates are represented by integer triples divided by $D$, sum the integer determinants and divide once by $6D^3$. Accumulate the resulting rational numbers across blocks, subtract cavities and add bodies before converting each final quantity to floating point. This also avoids losing significant digits under large translations.

For concentric cubes with half-widths $r=0.85$ and the next smaller binary64 number $s$, the exact reference for the represented inputs is $8(r^3-s^3)$. Subtracting the separately rounded boundary volumes gives $1.7763568394\times10^{-15}$, a **7.73%** error. The material result is $1.9251267247\times10^{-15}$, matching the reference rounded once. This test concerns the arithmetic of a mesh. The geometric error of a spline tessellation can be much larger.

## Failure handling

A failed report has `valid == False`, empty `bodies` and `boundaries`, and no oriented triangles, UVs or material volume. This keeps a partial answer from being mistaken for the complete material.

| `reason` | What to inspect |
| --- | --- |
| `not_watertight` | Inspect `shell.issues` and `shell.boundary_edges`. The interference check was skipped. |
| `interference` | Inspect `intersections.contacts` and `intersections.unresolved` for the implicated triangle pairs. |
| `pair_limit` | The search reached `max_pairs` before checking all candidates. Inspect any contacts already found and rerun with a larger limit for a complete check. |
| `inconsistent_containment` | A probe lay on a candidate surface or returned a winding outside zero and one. Inspect the geometry. |
| `indeterminate_volume` | A signed boundary or net body volume failed the positivity or floating-point range check, or the total overflowed. Check model units. |

The default budget is two million overlapping triangle pairs. It limits the interference phase. A successful result establishes the material arrangement under the chosen fill rule for this tessellation. It cannot recover assembly intent or guarantee the same separation between exact splines.

## Independent checks

The [audit](solid.py) uses a cube containing a toroidal cavity, an island with its own cavity inside the tube, a second void in the central opening and a separate cube. Forty trials transform these six boundaries with rotations, reflections, shear, scale and translation. They shuffle triangle rows and reverse randomly selected faces. For every ordered component pair, the audit uses the centroid of a different triangle as the probe and sums [oriented solid angles](https://doi.org/10.1109/TBME.1983.325207) over the other surface. This tests the entire ancestor chain independently of the ray traversal.

All 1,200 comparisons agreed. The largest deviation of the normalized solid angle from zero or one was $3.33\times10^{-16}$. The largest relative error in material volume against the transformed polyhedral formula was $7.77\times10^{-16}$. Separate tests cover edge and vertex hits, a grazing ray, thin walls, self-intersection, coincident faces, overflow and UV preservation on a synchronized spline bowl.

### Timings

A small cube sits inside a torus tube and an equal cube sits in the central opening. Their volume contributions cancel. For a torus of major radius 2 and minor radius 1 with $n$ samples around each circle, the expected volume is $(n\sin(2\pi/n))^2$. Times are medians of three calls to `classify_solid` on Python 3.12.14, NumPy 2.3.5, one OpenBLAS thread. They include interference, containment, orientation and volume, starting from a checked shell.

| Triangles | Interference candidates | Net volume | Median time |
| ---: | ---: | ---: | ---: |
| 1,176 | 7,695 | 38.584683710 | 25.83 ms |
| 4,632 | 30,009 | 39.253448115 | 77.80 ms |
| 18,456 | 119,137 | 39.422078789 | 301.13 ms |
| 73,752 | 473,341 | 39.464326866 | 1,068.32 ms |

An additional stress test gives the innermost cube first and scales successive half-widths from 1 to 256. The classifier recovered all 256 depths, 128 material bodies and the exact alternating volume of 67,502,080 cubic units.

## Next step

Add batched point location and signed distance on a classified solid. Distinguish material, void, exterior and boundary. Return the nearest triangle, barycentric coordinates and source UVs so an editor can identify the relevant spline face. Test points on shared edges and vertices, in torus holes and near thin walls.

## Reproduce

Run at the repository root with the package installed. Only the figure requires Matplotlib.

```sh
OPENBLAS_NUM_THREADS=1 python -W error -m unittest discover -s tests
OPENBLAS_NUM_THREADS=1 python -W error research/connected-cages/solid.py --audit
python research/connected-cages/solid.py --figure research/connected-cages/solid.png
```
