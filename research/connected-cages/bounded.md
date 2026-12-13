# Bounding the closest distance across trimmed faces

A [local projection](projection.md) can converge to a stationary point while a much closer point exists on the same spline. `project_trimmed_bounded` maintains a feasible position and a numerical lower bound across all supplied faces. If the search runs out of work, the caller can see how much the distance might still improve.

[Example](../../README.md#bound-the-closest-distance-across-trimmed-faces) · [Search](../../mesh_surf/_bounded_projection.py) · [Bounds](../../mesh_surf/_distance_bounds.py) · [Regression tests](../../tests/test_bounded_projection.py) · [Numerical audit](bounded.py)

![The distance gap falls below the requested tolerance after 22 cell splits. Two histograms show the work needed for 512 cubic and 512 quintic probes.](bounded.png)

The left plot follows the cubic example from the [local study](projection.md#boundaries-and-competing-minima). For the query $(0.96,0.54,0.38)$ the initial local solution is stationary at a distance of about 0.584. The third split finds a better solution at 0.0369. The next 19 splits narrow the global interval enough to meet the requested $10^{-7}$ gap. The right plot uses a separate $10^{-6}$ target across both test surfaces.

## Search and stopping conditions

1. Cover each retained region with the existing UV triangles clipped at native cell boundaries. Run the local solver at depth zero, including the optional mesh seed. The best evaluated spline point supplies the current distance $D$. The upper endpoint $U$ adds a numerical allowance.
2. For every intersected cell, combine the lower estimates below. A priority queue places the smallest estimate first. Discard a cell only if its lower bound reaches the current feasible distance. Across the retained union, use $L=\min(D,\min_i L_i)$, with $L=D$ for an empty queue.
3. If $U-L$ is small enough, stop. Otherwise quarter the most promising cell, subdividing the homogeneous nets and their derivatives. Clip from the native UV triangles each time to avoid accumulating errors on cut edges. A child inherits at least its parent's lower bound.
4. Evaluate the new polygon vertices on the original spline. If any beat $D$, restart constrained Newton from the best one in the original native triangle. Keep the sample if Newton does worse. Recheck the winning address on incident triangles and neighboring charts. The winning source, region and UV can all change.

This search creates temporary subdivisions inside a query. It leaves the control basis and edited cage unchanged. Each point has a separate queue and budget. Up to 32 queues run together. Cells from the same source are subdivided in batches, including cells at different depths. The initial coverage, local starts and clipping work depend on the input geometry. A split budget limits the number of subsequent cell expansions per query and gives no time guarantee.

| `reason` | Interpretation |
| --- | --- |
| `tolerance` | The global distance gap is within `distance_tolerance`. |
| `split_limit` | The per-point budget is exhausted. The queue minimum still contributes to $L$. |
| `depth_limit` | A cell with the smallest lower bound is already at the depth cap. |
| `precision_limit` | The remaining gap approaches the rounding allowance, a UV midpoint cannot be represented, or subdivision loses coverage at parameter precision. |

Only `tolerance` sets `resolved`. The local `converged` flag still tests the residual at the returned position. For example, with no Newton steps a sample can give an adequate distance even though a tangential correction remains. Conversely, the initial cubic projection above is locally converged with a large global gap. Even a tiny gap cannot distinguish equally close points on a cylinder.

## Four lower estimates

**Spatial box.** The distance from $p$ to a cell's enclosing axis-aligned box bounds its distance to every point of the cell.

**Directional support.** Let $n$ be a unit vector from the query toward the current candidate. The minimum of $n\cdot(x-p)$ over the cell's [coefficient boxes](../../mesh_surf/_spatial.py) bounds the same quantity on the spline. It also bounds distance because $n\cdot(x-p)\leq\lVert x-p\rVert$. Any direction is safe in exact arithmetic. A direction near the closest normal is especially effective for curved faces.

**Trim triangles.** Let $T$ be a retained UV triangle, $A$ the affine interpolant of its three evaluated corners and $S$ the spline. In model coordinate $j$, let $w_{uj}$ and $w_{vj}$ be the widths of the two partial derivative intervals over the cell. With $\Delta u,\Delta v$ the parameter spans of $T$,

$$
|S_j(x)-A_j(x)|\leq e_j=(w_{uj}\Delta u+w_{vj}\Delta v)/4.
$$

To see this, subtract an affine function with slopes at the interval midpoints. This leaves the interpolation error unchanged and bounds each remaining slope by half its original interval width. In a barycentric average the mean absolute deviation of a coordinate from its mean is at most half its range. Applying these two factors gives $1/4$. Subtract $\lVert e\rVert$ from a [support-plane distance bound](../../mesh_surf/_nearest.py) on the XYZ triangle, then take the minimum over the retained triangles in the cell. A planar affine face with a hole illustrates the advantage. A rectangular box includes the excluded center while the triangles respect the hole.

**Rational squared distance.** Write $S=X/W$ in a local frame, translating the query into that frame too. Expand $\lVert X-pW\rVert^2$ and $W^2$ in the same tensor Bernstein basis. The product of two basis functions on one axis satisfies

$$
B_i^n B_j^n=\frac{\binom{n}{i}\binom{n}{j}}{\binom{2n}{i+j}}B_{i+j}^{2n}.
$$

If every denominator coefficient is positive, squared distance is a convex combination of the ratios of corresponding coefficients. Clamp the smallest ratio to zero before taking a square root. On a ruled span, repeat after orthogonally dropping the direction of one ruling. This relaxation can remove a loose axial term even when a whole arc is equidistant. The implementation skips this estimate for nonpolynomial detail terms, unusable weights and nets with more than 36 coefficients, keeping the other estimates and avoiding large product tables.

Combine these by taking the maximum with zero. They are lower bounds in exact arithmetic. The implementation uses floating-point interval estimates with coefficient margins, a final allowance scaled by 512 machine epsilons and outward rounding of the endpoints. It does **not** certify every intermediate operation by directed rounding. The target is the spline restricted to the stored UV polygons. The distance interval excludes the separate modeling error of the traced cuts.

## Budget experiment

The audit reuses the [cubic and quintic graphs](projection.md#boundaries-and-competing-minima) and 512 fixed queries on each. The independent reference enumerates real stationary roots of each power-basis section and both endpoints. Every reference distance fell inside the interval at all three budgets. Increasing the budget never increased the upper bound or decreased the lower bound for these inputs.

| Surface | Split budget | Locally converged | Gap at most $10^{-6}$ | Largest gap | Largest distance error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cubic | 0 | 496 | 0 | 0.5831 | 0.5444 |
| Cubic | 8 | 511 | 5 | 0.1131 | 0.0561 |
| Cubic | 256 | 512 | 512 | 9.97e-7 | 1.39e-15 |
| Quintic | 0 | 397 | 0 | 0.4432 | 0.4430 |
| Quintic | 8 | 495 | 8 | 0.1532 | 0.1238 |
| Quintic | 256 | 512 | 512 | 9.995e-7 | 2.54e-14 |

With the default budget, the cubic used 18.71 splits on average and at most 37. The quintic used 21.05 on average and at most 59. One run on Python 3.12.14 and NumPy 2.3.5 took 3.68 and 6.21 seconds respectively for the two 512-point batches, including initialization. Use the local query for interactive estimates when the gap is unnecessary.

## Translation and precision

The table below records the [original world-coordinate implementation](https://github.com/abhi-k9/mesh-surf/tree/1fb5918a1e616522346a2c651051f63bf2887279). The [follow-up study](precision.md) runs the same experiment with a local frame for each surface and an independent reference for the rounded inputs.

The audit rotates a radius-two rational quarter cylinder and translates it by $(a,-a,a+6)$. Each run checks 24 points against the analytic radial and axial distance, including four points on the cylinder axis. All 72 intervals contained their references.

| Offset $a$ | Met a $10^{-8}$ gap | Maximum gap | Maximum distance error |
| ---: | ---: | ---: | ---: |
| 0 | 24/24 | 9.51e-9 | 6.66e-16 |
| 1,000 | 24/24 | 9.74e-9 | 1.03e-13 |
| 1,000,000 | 0/24 | 9.05e-7 | 1.20e-10 |

At the largest offset every query originally reported `precision_limit`. The world-coordinate rounding margins dominate the requested tolerance even when the returned positions are accurate. When the upper allowance alone exceeds the goal, the solver continues until the gap is within eight such allowances or another limit intervenes. This allows it to correct a poor initial solution first.

The current [audit](bounded.py) checks the stored controls and probes using an [80-digit reference](_ruled_reference.py). At the largest offset all 24 queries now reach the requested gap. The two versions use the same factor of 512 machine epsilons in their distance allowances. The local calculation excludes the world translation from the scale.

## Reproduce

Run from the repository root with the package installed. Only the figure requires Matplotlib.

```sh
OPENBLAS_NUM_THREADS=1 python -W error -m unittest discover -s tests
OPENBLAS_NUM_THREADS=1 python -W error research/connected-cages/bounded.py --audit
python research/connected-cages/bounded.py --figure research/connected-cages/bounded.png
```
