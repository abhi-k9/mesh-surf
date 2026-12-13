# Evaluating edits across chart cells

[Chart basis](../../mesh_surf/_chart.py) · [Shared evaluation](../../mesh_surf/_bezier.py) · [Tests](../../tests/test_chart_batches.py) · [Benchmark](chart_batches.py)

A local segment on a mesh chart replaces the central compact control by a locally refined cubic basis. At each sample its homogeneous correction is added to the base surface before rational projection. Contributions outside the central half of the chart vanish. This representation and its control IDs stay unchanged.

## Reuse basis evaluation

Previously each touched knot cell called the Bernstein evaluator separately for each axis and derivative order. For each chart quadrant, locate the samples using the requested side at knots. Map each active sample to its own knot interval and evaluate the univariate basis arrays across the batch. Each tensor product uses the correction net for its sample's cell. Scatter results back to input order.

Process up to 8,192 samples per block to cap the temporary gather at 131,072 four-component coefficients for the bicubic position field. For 128 or more samples per touched cell on average, sort indices once and contract each contiguous run against its fixed net. This avoids materializing a separate net per sample on dense grids. A single cell uses the ordinary tensor product. The threshold affects cost and floating-point operation order.

## Comparison

The table records the initial measurements before caching correction nets. The script replays the individual cell algorithm and the grouped algorithm on the same [mixed cage](cell_groups.md) at randomly ordered points on chart 2. The table shows medians of five interleaved calls, in milliseconds, after warm-up. Derivatives include position and all five first and second partials.

| Sites | Operation | Individual cells | Grouped |
| ---: | --- | ---: | ---: |
| 32 | Point | 1.934 | 1.463 |
| 32 | Normal | 3.259 | 2.314 |
| 32 | Derivatives | 4.195 | 2.367 |
| 4,096 | Point | 6.819 | 4.360 |
| 4,096 | Normal | 12.192 | 8.600 |
| 4,096 | Derivatives | 17.474 | 12.235 |
| 32,768 | Point | 19.575 | 23.844 |
| 32,768 | Normal | 45.989 | 42.237 |
| 32,768 | Derivatives | 59.786 | 57.647 |

The largest absolute change was $1.43 \times 10^{-14}$ or less in this run. Timings depend on load and site density. Dense point-only queries were slower here. Tests also compare scalar calls, control influences, broadcast inputs, both sides of a C⁰ knot and incomplete blocks.

## Reusing current corrections

Store the current homogeneous correction for a knot cell only when evaluation or a spatial bound needs it. There are at most six fields per cell, one for each pair of derivative orders with sum at most two. Each array is read-only. For a bicubic cell the six fields occupy $(16+12+12+8+9+8)\times4\times8=2{,}080$ bytes of array data. Dictionary overhead and extraction matrices are additional.

An edited LR control invalidates its incident cells. If a base control contributes to the reference blend, all corrections on that chart depend on it. An unrelated control leaves them intact. A successful segment insertion replaces the layout along with its cache. A no-op keeps both. This stores no edit history.

On 4,096 sites the following seven-run medians compare clearing just the correction nets before each call with leaving those same nets available. Each result matched the cold calculation exactly. Changing a single weight retained 56 of 72 cells on this fixture.

| Query | Array bytes on 72 cells | Cold | Reused |
| --- | ---: | ---: | ---: |
| Points | 36,864 | 4.548 ms | 3.740 ms |
| Normals | 92,160 | 8.685 ms | 6.989 ms |
| Second-order derivatives | 149,760 | 12.372 ms | 10.909 ms |

## Next step

A caller needing the point, both parameter tangents and the unit normal currently evaluates some of the same data twice. Add a first-order query sharing that work, including the limiting normal at singular cubic corners.

## Reproduce

```sh
OPENBLAS_NUM_THREADS=1 python -W error research/connected-cages/chart_batches.py --audit
python -W error -m unittest discover -s tests
```
