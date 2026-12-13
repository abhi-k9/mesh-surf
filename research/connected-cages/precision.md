# Projection far from the world origin

At a translation of one million model units, the [previous bounded search](bounded.md#translation-and-precision) stopped at `precision_limit` for all 24 cylinder probes. With one local frame per surface, all 24 meet the same $10^{-8}$ distance target. The largest gap fell from $9.05\times10^{-7}$ to about $9.51\times10^{-9}$. Both versions use 512 machine epsilons in the final distance allowances.

[Runnable example](../../README.md#measure-small-distances-far-from-the-origin) · [Regression tests](../../tests/test_projection_precision.py) · [Translation audit](precision.py) · [Cylinder audit](bounded.py) · [Independent reference](_ruled_reference.py)

![On the cubic, distance error remains near machine precision while input and world-coordinate errors grow with translation. On a tilted plane, the closest point and query round to the same XYZ.](precision.png)

## Where the origin belongs

Both [panels](../../mesh_surf/panel.py) and [connected cages](../../mesh_surf/spline_mesh.py) already keep their homogeneous controls relative to a fixed origin $o_i$. Let $s_i(u,v)$ denote the Euclidean surface in that frame. For a world probe $p$, the [local search](../../mesh_surf/_project_trim.py) uses

$$
q_i=p-o_i,\qquad r_i=s_i(u,v)-q_i,\qquad D_i=\lVert r_i\rVert.
$$

The position, samples, tangent-plane corrections, line search and [cell bounds](../../mesh_surf/_spatial.py) all use that frame. A panel cell can have its own shift relative to $o_i$. That shift stays in the calculation. Derivatives are translation invariant. Edits, trim polygons, native addresses and public surface evaluation retain their existing meaning.

The [bounded search](../../mesh_surf/_bounded_projection.py) compares scalar distances across surfaces. A current winner on face $i$ can supply the direction $r_i/\lVert r_i\rVert$ for a support bound on face $j$. The boxes on $j$ must still be compared with $q_j$. This matters when a later split replaces the initial winner. For the upper allowance the scale is the maximum of the winning distance, the largest absolute component of its local query and the local control scale across retained cells of that source. This covers cancellation near local zero. A large extent within one source can still limit precision.

Only the final `closest` field adds $o_i$ back. Use `distance` and the numerical interval for distance decisions. The interval applies to the supplied geometry and queries, restricted to the stored trim polygons. It does not cover prior input rounding, cut approximation, rounding of the final world point or uniqueness of the minimizing UV. These are numerical checks without a formal directed-rounding guarantee.

## An independent distance calculation

Rounding rotated, translated controls changes the cylinder slightly. The analytic answer for the ideal cylinder can therefore lie outside an accurate interval for the represented surface. The reference reads the binary64 inputs directly into 80-digit decimal arithmetic, before subtracting the probe. It does not use fitted UVs, extracted cell nets or the projection code.

All three experiments use rational Bézier surfaces whose two endpoints on each ruling have the same weight. In power form the displacement is $(A(u)+vB(u))/W(u)$. Write $a=A\cdot A$, $b=A\cdot B$, $c=B\cdot B$. With $c>0$, the best $v$ is $-b/c$ clamped to $[0,1]$. This leaves three possible squared distances,

$$
\frac{a}{W^2},\qquad \frac{ac-b^2}{cW^2},\qquad \frac{a+2b+c}{W^2}.
$$

For each fraction $N/D$, find extrema by bracketing sign changes of $N'D-ND'$ between successive extrema of that polynomial, recursively. Bisect up to 120 times. The branches meet with matching first derivatives at the clamp transitions. Evaluate the actual clamped distance at the candidates and both endpoints, then round the minimum to binary64 for comparison. A constant branch is covered by the endpoints or a transition with zero derivative. This reference is specific to noncollapsed straight rulings. The audits also cross-check it against analytic planes, a power-basis cubic and the nominal cylinder.

## Rotated cylinder

The [original probes](bounded.py) include four on the nominal axis, where the ideal model has a continuum of equally good angular positions. The slight perturbation of the controls and probes can lift this tie. Each row reports maxima over 24 queries. The first error column measures the change from the ideal cylinder to the decimal reference. The other two compare with that reference.

| Translation | Input change | Error in `distance` | Error using `closest` XYZ | Largest gap | Resolved |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 6.66e-16 | 4.44e-16 | 4.44e-16 | 9.51e-9 | 24/24 |
| 1,000 | 8.44e-14 | 4.44e-16 | 7.57e-14 | 9.51e-9 | 24/24 |
| 1,000,000 | 6.26e-11 | 2.68e-11 | 7.22e-11 | 9.51e-9 | 24/24 |

All 72 intervals contained their references. The largest distance error at one million came from an axial probe. Its near-tie is well within the requested gap. Even with an accurate distance, the returned point may change substantially under a small perturbation.

## Competing minima on a cubic

Translate the same cubic and 24 probes by $(2^k,-2^k,2^k)$ for $k=0,8,16,24,32,40$. Include the [difficult query](bounded.md#search-and-stopping-conditions) that first converges to the wrong branch. All 144 intervals contained the decimal references and met a $10^{-9}$ target. The largest distance error over the six translations was $3.33\times10^{-16}$.

At $k=40$ the rounded inputs changed the reference distances by up to $1.35\times10^{-4}$ relative to the original data. Recomputing distances from world XYZ gave up to $1.25\times10^{-4}$ error against those new references. The returned `distance` had at most $2.50\times10^{-16}$ error at that offset. These three measures are separate. Recentering data after import cannot recover detail already lost in storage.

## A small weighted feature

The plane $z=x/2$ spans $2^{-8}$ in both $x$ and $y$. At $2^{40}$ that width is only 16 binary64 spacings. The controls and probes are chosen as multiples of one spacing, $h=2^{-12}$, so translation preserves every input exactly. The first query in units of $h$ is $(5,8,3)$. Its foot is $(5.2,8,2.6)$ and the distance is $h/\sqrt{5}$. The reported world XYZ rounds to the query. The lower bound remains positive.

The audit changes the second row weight $w$ with the first row fixed at one. All 40 distances across five weights, four points and two translations agreed with the rounded decimal references and met the $10^{-12}$ gap. Distances and UVs were identical across translations. With $w=10^{-6}$, only one of four points passed the separate $10^{-14}$ local stationarity test at each translation.

For a target fractional position $t$ along the ramp the exact inverse is $u=t/(t+(1-t)w)$. Evaluating the nearest binary64 value and both neighbors shows that the other three probes need tangential corrections between $1.84\times10^{-14}$ and $7.87\times10^{-14}$ even at the best representable addresses. More Newton iterations cannot remove this error. Check `converged` separately when using the address for downstream geometry.

## Next step

Extend local coordinates to [surface contact](../../mesh_surf/_intersect.py). The audit compares two such small planes separated vertically by $32h$. Their Z ranges are disjoint by $24h$. Near zero the search excludes the pair immediately. At $2^{40}$ it exhausts a 16-pair budget without resolving separation. A shared frame for both operands should cover broad-phase boxes, separation tests and residuals before restoring world-space witnesses. Test grazing contacts and self-contact alongside this disjoint case. Keep public spatial bounds in world coordinates.

## Reproduce

Run from the repository root with the package installed. Only the figure requires Matplotlib.

```sh
OPENBLAS_NUM_THREADS=1 python -W error -m unittest discover -s tests
OPENBLAS_NUM_THREADS=1 python -W error research/connected-cages/bounded.py --audit
OPENBLAS_NUM_THREADS=1 python -W error research/connected-cages/precision.py --audit
python research/connected-cages/precision.py --figure research/connected-cages/precision.png
```
