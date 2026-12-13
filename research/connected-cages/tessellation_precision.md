# Tessellation error at large coordinates

[API example](../../README.md#evaluate-and-tessellate-a-trim) · [Tessellator](../../mesh_surf/_tessellate.py) · [Tests](../../tests/test_tessellation_precision.py) · [Numerical audit](tessellation_precision.py)

A shallow arch exposes two separate errors in a mesh. A chord misses the curve even with exact endpoints. A new vertex placed on that curve may itself be impossible to store accurately in world coordinates. Refinement can fix the first problem. It retains the second because the tessellator keeps existing vertices.

![A quadratic spline and its two stored approximations. A second plot shows a cubic error peaking between the probes above the tolerance.](tessellation_precision.png)

## A half-spacing arch

Let $h=2^{-12}$, the spacing of binary64 coordinates just above $2^{40}$. Give a quadratic Bézier strip the control heights $(0,h,0)$. Its height is $2hu(1-u)$, with a peak of $h/2$. Translate all coordinates by $2^{40}$. The input controls remain exact. The peak now rounds to the same height as both ends. The [earlier version](https://github.com/abhi-k9/mesh-surf/commit/d0a0753bbbc26c7c5cc5faa158a113b2e5700e0f) subtracted two rounded world positions, reported zero error and accepted two flat triangles.

At a target of $h/8$ the new results are as follows. Errors are in units of $h$.

| Origin | Depth allowed | Triangles | `max_error` | `max_vertex_error` | `reason` |
| --- | ---: | ---: | ---: | ---: | --- |
| 0 | 0 | 2 | 0.5 | 0 | `depth_limit` |
| $2^{40}$ | 0 | 2 | 0.5 | 0 | `depth_limit` |
| 0 | 10 | 6 | 0.125 | 0 | `None` |
| $2^{40}$ | 10 | 6 | 0.5 | 0.5 | `position_precision` |

At $-2^{40}$ the spacing in the direction of the arch is $h/2$. The peak is then representable. The tessellator checks the actual vertex residual, so it accepts that mesh too.

## Which triangle is measured?

Let $O$ be the evaluator's origin, $s$ the spline evaluated relative to $O$, and $V_i$ the world positions actually emitted for a triangle. At a UV address $p$ with barycentric coordinates $\lambda_i$, measure the residual

$$
r(p) = \left\| s(p) - \sum_{i=0}^{2} \lambda_i(p)(V_i-O) \right\|_2.
$$

- At corners, compare every incident chart address with the one vertex it uses. Include fixed targets from [paired trims](sync.md). The largest such residual is `max_vertex_error`.
- At edge midpoints, centroids and [spline cell probes](trim.md), interpolate the stored positions in the same local frame. A flat triangle can pass even if its centroid cannot be stored exactly. Only emitted positions have to survive rounding to world coordinates.
- When a split creates a vertex, reuse the local midpoint samples from both sides. A triangle enclosed by a protected seam uses its centroid instead. Update the running maximum only for new vertices. Old addresses and positions are unchanged.
- `max_error` includes the corner maximum. On a corner failure, return the last complete mesh with `truncated=True`. Synchronization withholds both meshes. The public spline evaluator still returns world coordinates.

This reuses the batched polynomial evaluations. The extra work consists of coordinate conversions and vector residuals, linear in the number of corners checked. A local frame cannot recover details already lost in the input control coordinates.

## Independent check over 576 strips

Use strips with coordinates $(96u,96v,2Au(1-u))$ in units of $h$, for integer $A$ from 1 through 32. Test targets $0.125h$, $0.375h$ and $0.55h$ with at most five splits in depth. All transverse coordinates are exact under the dyadic splits. The audit checks this against the output UVs and stored positions.

For each triangle let $e_i$ be its signed height residual at corner $i$ in units of $h$. Along the edge from $i$ to $j$, define $K_{ij}=2A(u_i-u_j)^2$. Then

$$
e(t)=(1-t)e_i+te_j+K_{ij}t(1-t).
$$

The midpoint follows at $t=1/2$. The centroid residual is the mean of the corner residuals plus $(K_{01}+K_{12}+K_{20})/9$. The single cell's corners and center are already among the probes. This gives an independent reference for the sampled maximum without calling the spline evaluator.

For the continuous maximum, fix $u$. The difference in height is affine in $v$, so its absolute value attains a maximum on the triangle boundary. Check both endpoints of each edge and the stationary point $t=1/2+(e_j-e_i)/(2K_{ij})$ when it exists in the interval. This measures the error at matching UVs.

Each row contains 96 runs. A reporting error means `max_error` disagrees with the sampled reference by more than $10^{-11}h$. A false pass means the mesh was accepted despite a sampled error above target by more than that allowance. A missed peak passes at the samples but exceeds target between them.

| Offset | Earlier reporting errors | Earlier false passes | New reporting errors | New false passes | New accepted meshes | Missed peaks among those accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 0 | 96 | 0 |
| $2^{32}$ | 8 | 0 | 0 | 0 | 96 | 0 |
| $2^{36}$ | 67 | 3 | 0 | 0 | 96 | 0 |
| $2^{38}$ | 87 | 2 | 0 | 0 | 95 | 4 |
| $2^{39}$ | 93 | 11 | 0 | 0 | 69 | 0 |
| $2^{40}$ | 96 | 13 | 0 | 0 | 39 | 1 |
| **Total** | **351** | **29** | **0** | **0** | **491** | **5** |

The largest new discrepancy with the sampled reference was below $2.5\times10^{-15}h$. Of 85 incomplete meshes, 84 stopped at a stored vertex and one reached the depth limit. The earlier version accepted 405 meshes, including the 29 false passes. Rounding could also inflate the measured error and force extra splits.

## Next step

The five missed peaks are a limitation of sampling. At $2^{40}$ with $A=28$, the largest probe gives $0.53125h$ against a target of $0.55h$. The continuous maximum is $4h/7$. The right plot shows the same limitation near zero. The cubic $3hu(1-u)(1-2u)$ vanishes at both ends and the midpoint. Its two triangle centroids give $2h/9$, below the $h/4$ target. Its true peak magnitude is $\sqrt{3}h/6$.

Add an optional conservative error bound over each retained UV triangle. The [bounded projection implementation](../../mesh_surf/_distance_bounds.py) already encloses curved triangles using derivative intervals. For triangles crossing spline cells, clip to each cell and compare each clipped corner with the original stored triangle. Add a bound on the remaining curved interpolation error. Refine only where the bound is too large and report any inconclusive cases separately from sampled passes. The quadratic and cubic counterexamples above give direct acceptance tests.

## Reproduce

Run from the repository root with the package installed. Only the figure needs Matplotlib. Run this same audit script with `--baseline` in an environment containing the linked earlier revision to reproduce the earlier columns.

```sh
OPENBLAS_NUM_THREADS=1 python -W error -m unittest discover -s tests
OPENBLAS_NUM_THREADS=1 python -W error research/connected-cages/tessellation_precision.py --audit
python research/connected-cages/tessellation_precision.py --figure research/connected-cages/tessellation_precision.png
```
