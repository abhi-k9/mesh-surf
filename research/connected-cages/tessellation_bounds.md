# Bounding error over a retained triangle

[Usage](../../README.md#bound-the-error-between-probes) · [Derivative enclosures](../../mesh_surf/_tessellation_bounds.py) · [Refinement](../../mesh_surf/_tessellate.py) · [Tests](../../tests/test_tessellation_bounds.py) · [Reproduction script](tessellation_bounds.py)

For a triangle $T$ in native UV coordinates, let $L$ interpolate its three **stored** positions. With `bounded=True`, a successful tessellation requests a numerical upper bound on

$$
E_T=\max_{p\in T} \lVert S(p)-L(p)\rVert_2
$$

for every triangle. This measures positional error at corresponding parameters. A user can inspect `error_bounds` in triangle order, its maximum `error_bound`, and the sampled `max_error` on the same mesh. Inspect `truncated` before relying on the result. The calculation covers the retained polygons. Accuracy of the cut that produced those polygons, [seam gaps](seam_bounds.md), normals and topology need separate checks.

![A degree-five strip vanishes at all probes of the first mesh. The second plot compares continuous residuals on the lower boundary of the refined mesh with the numerical upper bound of each incident triangle.](tessellation_bounds.png)

## A feature invisible at the samples

Measure height in units of $h=2^{-12}$. Use a strip with degree five in $u$, degree one in $v$, and Bernstein control heights $(0,1,-7/4,7/4,-1,0)$. Its height is

$$
z(u)/h = 45u(u-1/3)(u-1/2)(u-2/3)(u-1).
$$

All initial corners, midpoints, centroids and cell probes lie at those five roots. The first two flat triangles pass the sampled test even at a target of $0.05h$. The true peak is $0.214296h$. The same issue affects the [cubic example](tessellation_precision.md#follow-up-on-full-triangle-bounds) with a smaller miss.

| Degree | Target | Mode | Triangles | Sampled | Continuous | Upper bound |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 3 | 0.25 | Sampled | 2 | 0.222222 | 0.288675 | — |
| 3 | 0.25 | Bounded | 24 | 0.105469 | 0.105792 | 0.140625 |
| 5 | 0.05 | Sampled | 2 | < 0.000001 | 0.214296 | — |
| 5 | 0.05 | Bounded | 104 | 0.028197 | 0.028258 | 0.036621 |

For these strips, fixing $u$ makes the height error affine in $v$. Its absolute maximum therefore occurs on a triangle edge. On each nonvertical edge, subtract the line through the stored endpoint heights and evaluate the polynomial at its endpoints and all interior real roots of its derivative. The script checks the maximum for **each** triangle. The right plot shows just the lower boundary of the strip, with a separate upper bound from each incident triangle.

## How the bound works

The [local coordinate calculation](tessellation_precision.md#which-triangle-is-measured) preserves small features at large offsets. For any triangle, let $I S$ interpolate the evaluated spline at its corners. A convex combination cannot amplify the largest corner residual, so

$$
E_T\le \max_i\lVert S(p_i)-L(p_i)\rVert_2+
\max_{p\in T}\lVert S(p)-I S(p)\rVert_2.
$$

The first term includes rounding, chart joins and fixed seam positions. The second term depends on variation of the spline inside the triangle.

### Derivative ranges

Intersect the triangle's UV bounding rectangle with every overlapping native cell on its chart. This also covers any cell fragment lying outside the triangle but inside its rectangle. The extra area can make the bound loose near holes or narrow cuts. No knot edge or auxiliary triangle is added to the output.

[Restrict the six homogeneous Bernstein nets](restrictions.md) for position, first and second partials to the overlapping rectangles. Work in native parameter units, using the existing derivative nets to avoid differencing near-coincident restricted coefficients. Center the numerator locally. Take each component's coefficient hull and add the [compact edit intervals](../../mesh_surf/_mesh_bounds.py), including any corner coordinate change. Apply the same [rational quotient rule](../../mesh_surf/_bezier.py) as the point evaluator with interval operands. Positive control weights supply a denominator floor when independent detail intervals reach zero.

### Crossing a knot

Use $a,b$ for the triangle's spans in $u,v$. Let $W_u,W_v$ be the componentwise widths of the union of derivative intervals over all participating cells. For every component the interpolation remainder is bounded by

$$
B_1=(a W_u+b W_v)/4.
$$

Subtract the affine function whose gradient is the midpoint of these intervals. Interpolation reproduces it exactly. Integrating the residual derivative from an interior point to each vertex costs at most half the interval width times each absolute coordinate displacement. With the point's barycentric weights, the mean absolute displacement from its mean is at most half the coordinate span. This is the same cancellation used for [bounded point projection](../../mesh_surf/_distance_bounds.py). The argument applies piecewise across a continuous join with different one-sided tangents.

### Within a smooth cell

When a single cell contains the rectangle, bound the absolute second partials componentwise by $M_{uu},M_{uv},M_{vv}$. The Taylor remainder gives

$$
B_2=(a^2M_{uu}+2abM_{uv}+b^2M_{vv})/8.
$$

The barycentric sum cancels the first-order term. The coordinate variances are at most $a^2/4$ and $b^2/4$. Cauchy–Schwarz bounds the mean absolute product of the two deviations by $ab/4$. The Taylor factor is $1/2$. Use the componentwise minimum of $B_1$ and $B_2$ before taking the Euclidean norm. Crossing a tangent jump precludes this second test. Two affine spans forming a ridge have zero individual Hessians and a nonzero chord error.

### Reuse and stopping rules

The three edge midpoints divide a triangle into four similar triangles. Their spans halve, so the same derivative intervals give $B_1/2$ and, where available, $B_2/4$. For this alternative bound use the greatest residual at the original corners and midpoints. Allow for displacement of the evaluated UV midpoints by one coordinate spacing times the derivative magnitudes. Take the tighter of the two bounds and retain any larger measured residual. These four triangles are only a calculation and consume no mesh budget.

A triangle incident to a [fixed seam](seam_bounds.md#checking-the-face-beside-a-fixed-edge) can repeat the calculation with up to 64 intervals per side. Only the bound uses the extra samples. The standard probe set for `max_error` stays the same.

The code caches native nets for one call, processes up to 1,024 triangles per batch, and carries unchanged triangles' bounds through subsequent splits. The normal conformity rules still apply. If any triangle fails only the bound, its edges request splits even when all probes pass. The existing `max_depth` and `max_triangles` limits still return the last complete pass.

The enclosures use binary64 arithmetic, an allowance scaled by $512$ machine epsilons for the local geometry and derivative terms, and a final outward rounding step. They are numerical checks without directed rounding throughout. A nonfinite enclosure cannot pass. A `position_precision` stop means a stored vertex exceeds tolerance. A `bound_precision` stop means the model scale or a retained corner leaves insufficient room for the numerical allowance. Further splits preserve those vertices. Either stop withholds both meshes during synchronization.

## Translated quadratic sweep

Repeat the [576 cases](tessellation_precision.md#independent-check-over-576-strips) with the same coordinates, offsets, tolerances and maximum depth of five. Compare **every** returned triangle with its analytic continuous maximum, including those in incomplete meshes.

| Offset | Sampled passes above target | Bounded passes | Vertex precision stops | Bound precision stops |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0 | 96 | 0 | 0 |
| $2^{32}$ | 0 | 96 | 0 | 0 |
| $2^{36}$ | 0 | 96 | 0 | 0 |
| $2^{38}$ | 4 | 75 | 0 | 21 |
| $2^{39}$ | 0 | 64 | 11 | 21 |
| $2^{40}$ | 1 | 39 | 57 | 0 |
| **Total** | **5** | **466** | **68** | **42** |

All 466 bounded passes met the continuous target. For the four earlier misses at $2^{38}$ a corner residual already equals the requested tolerance. The code stops at 18 triangles with `bound_precision`. At $2^{40}$ and rise 28, the earlier maximum was $4h/7$ against a target of $0.55h$. The refined mesh has 164 triangles with a maximum of $0.5h$ and a bound of $0.513672h$. Ten of the 110 incomplete meshes did satisfy the analytic target. This is the cost of reserving a numerical margin.

## Cost on trimmed and edited surfaces

The table records the original study, before the [obtuse triangle split rule](seam_bounds.md#an-interior-diagonal-that-survives-every-pass) and [batched restriction](restrictions.md) changes. The timings are medians of five calls per existing view using Python 3.12 and NumPy 2.3.5 with one OpenBLAS thread. Timings depend on load. The [trim audit](trim.md) supplies the fixtures and the exact quadratic reference for the hole. The local edit check uses 64 seeded barycentric samples per triangle and can underestimate the maximum.

| Surface | Target | Mode | Triangles | Independent check | Upper bound | Median |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Bowl with a hole | 0.005 | Sampled | 487 | 0.004862 | — | 6.60 ms |
| Bowl with a hole | 0.005 | Bounded | 661 | 0.004862 | 0.004996 | 56.71 ms |
| Local control edit | 0.003 | Sampled | 334 | 0.002922 | — | 36.38 ms |
| Local control edit | 0.003 | Bounded | 1,324 | 0.002360 | 0.002704 | 393.96 ms |

With the current split rule the local edit takes 362 sampled triangles or 984 bounded triangles. The independent checks and maximum bound agree with the table to the displayed precision. The [timing comparison](restrictions.md#validation-and-cost) uses the same refinement rule on both sides to isolate the cost of restriction.

## Follow-up on paired seam traces

In the [rational straight cut](sync.md) with weight ratio 3, use `gap_tolerance=0.004533` and `chord_tolerance=0.02`. The 11 original segments have a sampled trace gap of 0.00452958539 and an analytic maximum of 0.00453612455. Both face meshes can pass even though the smaller gap target is exceeded. The [seam bounds study](seam_bounds.md) shows how `bounded=True` now checks both quantities and refines this seam to 12 segments.

## Reproduce

Run from the repository root with the package installed. Only the figure needs Matplotlib.

```sh
OPENBLAS_NUM_THREADS=1 python -W error -m unittest discover -s tests
OPENBLAS_NUM_THREADS=1 python -W error research/connected-cages/tessellation_bounds.py --audit
python research/connected-cages/tessellation_bounds.py --figure research/connected-cages/tessellation_bounds.png
```
