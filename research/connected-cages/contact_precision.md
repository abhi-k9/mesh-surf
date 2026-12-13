# Surface contact far from the world origin

Two parallel panels can appear to touch when their evaluated midpoints round to the same world coordinates. In the [example](../../README.md#check-small-clearances-far-from-the-origin), the true distance is about 0.916 times the spacing of representable world coordinates. The contact test now distinguishes a tolerance of 0.90 spacings from one of 0.95 spacings even though the returned XYZ pair is identical.

[Contact search](../../mesh_surf/_intersect.py) · [Bounds](../../mesh_surf/_spatial.py) · [Marcher](../../mesh_surf/_continuation.py) · [Regression tests](../../tests/test_contact_precision.py) · [Numerical audit](contact_precision.py)

![Two separated planes have witnesses in the same rounding cell. The error in the reported distance stays small as the error from subtracting world positions increases.](contact_precision.png)

## Coordinates used in a query

Let $a,b$ be the world origins already stored by two surfaces, and $p,q$ the positions evaluated relative to those origins. Pick a common origin $c$ by clamping zero between $a$ and $b$ on each axis. This is symmetric in the operands, avoids adding large coordinates and gives $c=a$ for a self query.

- **Spatial bounds.** The control hulls, cell boxes, coefficient supports, projected gaps and [isolation tests](isolation.md) use the same translated coordinates. The first surface's Bernstein net starts at $a-c$ plus any cell shift. The second uses $b-c$ and its own cell shift. Subdivision keeps these offsets fixed. Rounding allowances use the resulting local scales. Unresolved boxes are translated back and rounded outwards. Public `spatial_bounds` still returns world coordinates.
- **Residuals.** For distinct surfaces, accumulate $a_i-b_i+p_i-q_i$ with `math.fsum` on each axis. This avoids forming either rounded world point and retains low bits when the two origins differ substantially. For sites on the same surface simply subtract $p-q$. The distance and Gauss–Newton correction use the same displacement. [Tangencies and overlap boundaries](singular.md) use the same calculation.
- **Intersection curves.** The [tracer](tracing.md) keeps the midpoint of each position pair relative to $c$ throughout prediction, plane correction, chord checks, seam handoffs and [junction matching](graph.md). This lets the tracer reuse search witnesses at the original tolerance. Each public site adds its own surface origin back once. Keep UVs and chart IDs for further evaluation, especially when several samples round to one XYZ.
- **Synchronized trims.** Compute trace gaps in the shared frame. Before welding, check the actual rounded endpoints against each trace and the straight chord through those endpoints. A `position_precision` issue withholds both meshes if that final check fails. A smaller intersection residual alone cannot improve the spacing of the output coordinates.

This is numerical geometry. The bounds include safety margins without a formal rounding certificate. A common translation cannot recover detail lost in the inputs, correct a poorly conditioned parameterization, or remove the effect of a large extent within one surface. A contact is a pair within tolerance. Its distance is specific to those sites and need not be the global minimum.

## Clearance sweep

Set $h=2^{-12}$, the binary64 spacing at $2^{40}$. For odd $m$ from 1 through 31 use the two bilinear panels

$$
A(u,v)=h(16u,16v,mu),\qquad B(s,t)=h(16s,16t,ms+1).
$$

Their exact normal gap is $16h/\sqrt{256+m^2}$. The nearest pair about the center lies inside both squares. Translate every axis by $2^k$ for 13 choices of $k$ from 0 to 40. The controls remain exactly representable throughout. Try both operand orders at 99% and 101% of the analytic gap, with no subdivision. This gives 832 decisions. For each returned witness, evaluate the analytic displacement from both UV pairs with 70-digit decimal arithmetic.

| Outcome | [Previous implementation](https://github.com/abhi-k9/mesh-surf/tree/3eb9951248057065542767f21a935b4e77f5c46b) | Shared coordinates |
| --- | ---: | ---: |
| Correct exclusion or valid witness | 480 | 832 |
| Contact reported below the true gap | 76 | 0 |
| Contact exists within tolerance but the returned sites exceed it | 36 | 0 |
| Undecided at depth zero | 240 | 0 |
| Incorrect exclusion | 0 | 0 |

At the largest offset the earlier implementation returned 32 false contacts and 30 invalid site pairs in 64 queries. All 64 now pass. Across all 416 accepted witnesses the largest absolute distance error was $1.77\times10^{-19}$ or less. Recomputing the same distances by subtracting rounded XYZ gave errors up to $2.44\times10^{-4}$.

## Geometry and search work

The following examples use integer multiples of $h$ for their controls. Results at a translation of $2^{40}$ match the new results at zero. Pair counts are counts of overlapping pieces inspected after spatial pruning. The budgets remain fixed.

| Case | Earlier search at $2^{40}$ | Shared coordinates at $2^{40}$ |
| --- | --- | --- |
| [Disjoint panels](precision.md#follow-up-on-surface-contact), budget 16 | Budget exhausted, 5 unresolved | Clear before any pair checks |
| Bowl missing a plane by $h$, budget 64 | Budget exhausted, 42 unresolved | Clear after 34 checks |
| Singular search on the same bowl | 17 checks, 1 unresolved | 3 checks, none unresolved |
| Cubic self-crossing, budget 512 | Budget exhausted, 315 unresolved | 355 checks, 27 witnesses, none unresolved |
| Saddle section | 7 nodes, 5 edges, 3 paths | 5 nodes, 4 edges, 2 paths |
| Circular section | 4 unfinished arcs | 1 closed loop |

The self-crossing joins $u=1/4$ to $u=3/4$. The saddle has two straight branches meeting at $(1/3,2/3)$. The circle has radius $16h$. The 50 traced chords have maximum sag about $0.0325h$ against a $0.04h$ target, measured in the analytic section via UV.

For the [synchronized circular trim](sync.md) the gap tolerance is $0.002h$ and the chord tolerance is $0.5h$. At zero and at $2^{30}$ the reported maximum trace gap agrees with the analytic midpoint check at about $1.99\times10^{-7}$. At $2^{35}$ and $2^{40}$ the requested endpoint accuracy exceeds what the rounded seam achieves. Both cases report `position_precision`. The graph and UV traces remain usable.

## Next step

Apply the same distinction between spline error and stored vertex precision to [interior tessellation](../../mesh_surf/_tessellate.py). The audit ends with a quadratic arch whose control heights are $(0,h,0)$. Its true midpoint height is $h/2$. With no subdivision and a requested chord error of $h/8$, the initial mesh correctly fails near zero. At $2^{40}$ both the surface samples and the corners round to the same height, so the current tessellator incorrectly reports zero error. Evaluate its probes in local coordinates and compare them with the actual stored mesh, including vertex rounding and any protected seams.

## Reproduce

Run from the repository root with the package installed. Only the figure needs Matplotlib. To repeat the earlier measurements, run this same script with `--baseline` in an environment containing the linked revision.

```sh
OPENBLAS_NUM_THREADS=1 python -W error -m unittest discover -s tests
OPENBLAS_NUM_THREADS=1 python -W error research/connected-cages/contact_precision.py --audit
python research/connected-cages/contact_precision.py --figure research/connected-cages/contact_precision.png
```
