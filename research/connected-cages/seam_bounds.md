# Bounding gaps along paired trim traces

[API example](../../README.md#bound-the-gap-along-a-seam) · [Trace bounds](../../mesh_surf/_seam_bounds.py) · [Paired refinement](../../mesh_surf/_paired.py) · [Tests](../../tests/test_seam_bounds.py) · [Reproduction script](seam_bounds.py)

Two faces can meet along a straight line and traverse it at different speeds. Interpolating their respective UV addresses gives two positions $A(t)$ and $B(t)$ for the same fraction $t$ of a shared segment. The quantity of interest before welding is

$$
G=\max_{0\le t\le 1}\lVert A(t)-B(t)\rVert_2.
$$

This measures agreement under the chosen correspondence. Closest points can have zero distance throughout this example. Once the faces share vertex indices, measuring the separation of the mesh endpoints would also give zero.

With `bounded=True`, `synchronize_trims` requires a numerical upper bound on $G$ for each shared chord as well as a [full-triangle bound](tessellation_bounds.md) on each mesh. Sampled mode remains the default.

![Left, the endpoints and quarter probes agree on a degree-five wall but miss two peaks. Right, the maximum gap of a rational trace exceeds tolerance between two adjacent probes even after additional sampling.](seam_bounds.png)

## A decision that more probes alone cannot make

Use the [weighted wall](sync.md#independent-check-for-the-weighted-wall) with $x=3s/(1+2s)$ and a plane with $x=u$. The initial graph has 11 chords. At a gap target of 0.004533 the five standard samples accept all 11. The true peak on chord 6 is 0.00453612455. The bounded pass inserts one paired site, corrects it on both surfaces and rebuilds both trims.

| Gap target | Shared segment budget | Largest measured gap | Analytic maximum | Upper bound | Result |
| ---: | ---: | ---: | ---: | ---: | --- |
| 0.004533 | 11 | 0.00452958539 | 0.00453612455 | — | Sampled pass above target |
| 0.004535 | 11 | 0.00453339170 | 0.00453612455 | 0.00453722376 | `segment_limit` |
| 0.004540 | 11 | 0.00453339170 | 0.00453612455 | 0.00453722376 | Bounded pass, 11 chords |
| 0.004533 | 12 or more | 0.00393274152 | 0.00393701837 | 0.00395382922 | Bounded pass, 12 chords |

The second row is the enlarged view on the right. Even the finer 33-site measurement stays below the target. Only the upper bound prevents acceptance. The third row shows why the calculation tries a tighter bound before requesting a graph change. For all four rows the mesh tolerance is 0.02.

The left plot uses a deliberately simplified graph. Keep only the endpoints of a straight cut across a plane and a degree-five wall with $x(s)=s+f(s)$, where

$$
f(s)=s(s-1/4)(s-1/2)(s-3/4)(s-1).
$$

All five original probes coincide, to floating-point precision. Stationary points of $f$ give a maximum gap of 0.00354632. With a gap target of 0.001 the bounded result has 10 chords. On each chord the plane coordinate is an affine function of $s$. Subtract it from $x(s)$ and check both endpoints and all real stationary points in the interval. The largest gap is 0.0005295203 and its reported upper bound across the seam is 0.0005333165.

## Derivation

Let $D=A-B$. Each trace linearly interpolates its native addresses from $p$ to $p+d$. For the corresponding surface $S$,

$$
A' = S_u d_u + S_v d_v,\qquad
A'' = S_{uu}d_u^2 + 2S_{uv}d_ud_v + S_{vv}d_v^2 .
$$

Use the [same native derivative intervals](../../mesh_surf/_cell_bounds.py) as triangle refinement. Intersect the UV rectangle of the chord with overlapping knot and detail cells. A constant coordinate can lie exactly on an internal knot or a chart boundary. Include the incident cells in the calculation. Take the componentwise range of each trace's first derivative across its cells. Adding the widths for the two traces gives $W$, a bound on the width of $D'$. If both rectangles fit inside smooth cells, subtract the signed second derivative intervals and take their componentwise maximum absolute values $M$.

Take a subinterval of length $h$ in the original chord fraction and write $r$ for the local fraction within it. Let $L$ linearly interpolate the endpoint values of the vector $D$. The componentwise residual satisfies

$$
|D-L| \le r(1-r)\min(h W, h^2 M/2).
$$

For the first term, write the residual as $hr(1-r)$ times the difference between the two mean derivatives on either side of the evaluation point. Each average lies within the derivative range. This argument survives a tangent jump. The second term follows from the linear interpolation remainder on a smooth interval. Omit it across cell boundaries. A piecewise affine ridge can have zero second derivative on every span and still have a gap between probes.

Let $C$ be the Euclidean norm of the vector minimum above. With endpoint gap magnitudes $g_0,g_1$, the triangle inequality gives

$$
\lVert D\rVert_2 \le (1-r)g_0 + r g_1 + C r(1-r).
$$

The maximum of this quadratic is $\max(g_0,g_1)$ plus $\max(0,C-|g_1-g_0|)^2/(4C)$ for $C>0$. The correction vanishes when $C=0$.

## Numerical checks and work limits

- Evaluate the traces in a [shared local coordinate frame](contact_precision.md) and retain the largest measured gap. Compare the whole-chord enclosure with the maximum over its four quarters. The endpoints-only calculation remains useful when translated UV coordinates have coarse spacing.
- If all probes pass but the enclosure still exceeds tolerance, try 32 subintervals using the same derivative ranges and 28 additional evaluations per side. This fixed calculation adds no mesh vertices. When necessary, the existing [paired corrector](sync.md#pairing-and-refinement) splits the chord on both sides within `max_segments` and `max_depth`.
- Recheck the actual selected boundary addresses after repartitioning, including the opposite bank of an existing chart seam. Each `TrimSeam.gap_bounds` tuple follows the graph direction across its spans, with one value per consecutive pair of vertex IDs. `gap_bound` is the maximum across a seam or report. `max_gap` remains a measured value, including extra probes when used.
- Allow four native coordinate spacings for interior UV interpolation, weighted by the enclosed partial magnitudes. Clamp probes to the endpoint rectangle. Add a local scale and derivative allowance of 512 machine epsilons and round the final value outward. These are numerical enclosures in binary64 without directed rounding throughout. A nonfinite result cannot pass.
- If a retained endpoint and the fixed numerical allowance preclude a pass, report `bound_precision`. An exhausted work budget can also leave a safe segment unresolved. Inspect `issue.gap`, `issue.gap_bound`, `edge` and `chord` when available. A failed synchronization returns neither mesh.

## Independent sweep and cost

The audit varies the rational wall weight over 0.25, 0.35, 0.6, 0.9, 1.2, 2, 3 and 5, using both operand orders. It checks every reported segment against the [analytic stationary point](sync.md#independent-check-for-the-weighted-wall). All 64 pairs passed and all 2,100 individual bounds covered the corresponding maxima. The last column compares the bound and the true peak of each final seam, normalized by its requested tolerance.

| Target | Chords checked | Largest excess as a fraction of target |
| ---: | ---: | ---: |
| 0.004533 | 186 | 0.0049122 |
| 0.001 | 326 | 0.0010392 |
| 0.00025 | 624 | 0.0002751 |
| 0.0001 | 964 | 0.0002454 |

The following medians cover five full synchronizations of two existing views at weight 3. They include both face tessellations, any graph refinement and the final boundary checks. Timings depend on load. These runs used Python 3.12, NumPy 2.3.5 and one OpenBLAS thread.

| Gap target | Sampled | Bounded | Chords in each mode |
| ---: | ---: | ---: | --- |
| 0.004533 | 7.45 ms | 28.76 ms | 11 sampled, 12 bounded |
| 0.00025 | 44.74 ms | 81.44 ms | 43 in both modes |

## When the gap vanishes

The same two traces can agree at every parameter and still miss their straight edge. Let $L(t)$ interpolate the **stored** endpoints and bound

$
D=\max_{0\le t\le1}\max(\lVert A(t)-L(t)\rVert_2,\lVert B(t)-L(t)\rVert_2).
$

Subtracting $L$ preserves derivative widths and second derivatives. Take the componentwise maximum of the two trace widths and likewise for the absolute second derivative bounds. This gives a common remainder for both traces. The larger residual at each probe bounds either endpoint value in the interpolation inequality above. Both tests share derivative restrictions and extra probes. A failure of either test requests one paired split. The final check uses the selected banks and the shared junction positions after rounding to world coordinates.

Give both faces the quintic coordinate $s+f(s)$ above. The eight original graph chords have a measured peak of 0.00165657 at the standard sites. The stationary points give 0.00167726705. Even 33 sites miss a tolerance violation at 0.001677. With the segment budget fixed at eight the limiting chord reports `error` of 0.00167687539 and `chord_bound` of 0.00167824622. Its `gap_bound` is only 0.00000219.

## An interior diagonal that survives every pass

At a chord tolerance of 0.001665 paired refinement splits both end segments. One face contains a diagonal from $(1,0)$ to $(0.5,0.5)$. Its midpoint has zero residual. On the adjacent triangle a shorter edge fails. Splitting that edge alone makes a new triangle with the same diagonal and a failing shorter edge on the other side. After ten passes the measured error is still 0.0028931.

When one or both shorter edges fail in an obtuse triangle, also mark the edge opposite the obtuse angle. Detect the angle by a negative dot product of the two outgoing sides after dividing UV differences by the full native axis spans. This keeps the decision independent of parameter units. Both incident triangles use the same split. The existing constraints still take priority over additional marks, so the faces cannot change their shared boundary independently.

Both faces now finish in four passes with 215 triangles each and ten shared segments. The highest bound is 0.00156637. The largest continuous error is 0.00112624. To check each triangle, hold $u$ fixed. The residual is affine along that slice and its norm attains a maximum on the boundary. The audit finds stationary points of the quintic minus the stored line on each edge and allows for transverse endpoint rounding.

## Checking the face beside a fixed edge

At a looser target of 0.002 the eight original segments already satisfy the seam check. Even as the height of an adjacent triangle tends to zero, its width still spans the fixed edge. The original [triangle bound](tessellation_bounds.md#reuse-and-stopping-rules) stayed at 0.00238946 through ten passes.

If a triangle has a fixed side, passes its ordinary probes and fails the bound, subdivide it **only in the calculation**. Use a triangular lattice with $n=4,8,16,32,64$ intervals per side. Its small triangles are similar to the original at scale $1/n$. The affine interpolant is always the one through the three stored vertices. If $P_n$ is the largest observed residual through this level, use

$
P_n+\left\|\min(B_1/n,B_2/n^2)\right\|_2.
$

Here $B_1$ and $B_2$ are the original componentwise remainders. Only $B_1$ applies across tangent jumps. Every subtriangle corner has been checked, so interpolation of its residuals costs at most $P_n$. Account for six spacings per interpolated UV component, weighted by the norm of the corresponding partial bound, and retain the existing floating-point allowance.

Reuse coarse sites and evaluate at most 8,192 new points in one batch. Stop when the bound passes or when the measured peak plus the smallest available remainder already rules out a pass by this method. The lattice changes neither the triangle budget nor the standard `max_error` probes. If the check remains inconclusive, ordinary refinement still applies.

| Target | Shared chords | Triangles per face | Continuous maximum | Largest triangle bound |
| ---: | ---: | ---: | ---: | ---: |
| 0.002 | 8 | 161 | 0.001677267 | 0.001983643 |
| 0.00168 | 8 | 175 | 0.001677267 | 0.001679738 |
| 0.001679 | 8 | 175 | 0.001677267 | 0.001677591 |
| 0.001665 | 10 | 215 | 0.001126245 | 0.001566366 |
| 0.0001 | 28 | 2,959 | 0.000095144 | 0.000099662 |

The first three runs preserve the graph object. At the tightest target, two short edges can fail together while the long diagonal passes its midpoint check. The obtuse-angle rule above covers that case as well.

## Cost of derivative restrictions

The tightest case contains 5,918 triangles with many distinct native intervals. [Batched Bernstein restriction](restrictions.md) forms the matrices for position and derivative nets together. The study compares identical mesh outputs, bounds and run times on four workloads.

## Reproduce

Run from the repository root with the package installed. Only the figure needs Matplotlib.

```sh
OPENBLAS_NUM_THREADS=1 python -W error -m unittest discover -s tests
OPENBLAS_NUM_THREADS=1 python -W error research/connected-cages/seam_bounds.py --audit
python research/connected-cages/seam_bounds.py --figure research/connected-cages/seam_bounds.png
```
