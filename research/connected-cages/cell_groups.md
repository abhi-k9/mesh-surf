# Grouping derivative bounds across cells

[Interval implementation](../../mesh_surf/_cell_bounds.py) · [Algebraic and overlap tests](../../tests/test_cell_bounds.py) · [Reproduction script](cell_groups.py)

## Edited cages

The [Bernstein recurrence](restrictions.md) made restriction cheaper on a single cell. A local knot segment can leave many small cells. On the edited quad, 84 cells yielded 480 separate derivative calculations across tessellation passes. Each repeated the same interval operations for rational first and second derivatives.

Keep the original leading cell dimension of the six homogeneous fields. Group cells from the same chart corner, which share one coordinate frame, set of compact edits and denominator floor. Intersect up to 128 cells at a time with a query batch. Pass at most 1,024 clipped rectangles at a time to the restriction and quotient calculation. Each row uses its own cell's knots, coefficients, derivative units and local anchor.

One query can intersect many cells in a batch. The reduction must include **every** repeated row index. In particular, a path lying on a constant knot belongs to both incident cells. The triangle test combines first derivative hulls and only takes a second derivative remainder from a cell containing the whole rectangle. The seam test accumulates directional derivatives and includes both incident values at constant knots. A crossing without a containing smooth cell retains the first derivative test.

## Checks

The audit splits the same groups back into one-cell batches as a reference. Both runs must give identical vertices, triangles, UVs, boundary edges, regions and charts, with numerically equivalent bounds. It also checks 64 independent barycentric points per triangle. The mixed example uses seven evaluation charts, a weighted crease, two local knot segments and two displaced rational controls.

| Surface | Triangles | Individual batches | Grouped batches | Individual median | Grouped median |
| --- | ---: | ---: | ---: | ---: | ---: |
| Edited quad | 984 | 480 | 28 | 854 ms | 210 ms |
| Edited quad and triangle | 504 | 933 | 121 | 1,765 ms | 555 ms |

The table uses three interleaved bounded tessellations on each existing view with one OpenBLAS thread. Timings depend on load. The reference includes the cost of separating the groups and recreating their array views. Batch counts describe work independently of timing.

## Rational panels

Panel knot rectangles share their degree and have independent local origins. Translation cancels in the partial derivatives. Each interval is centered at its own restricted homogeneous position before projection. Keep its original model scale for roundoff. Using a single scale for all cells would let a distant control force a precision stop elsewhere on the panel. The regression includes a panel with 130 cells and a distant endpoint at $2^{34}$.

The audit uses cubic rational panels with 10 and 19 controls along each axis, a sinusoidal height field, weights $1+0.2uv$ on the control lattice and a chord target of 0.008. Both are checked against the one-cell reference above.

| Knot cells | Triangles | Individual batches | Grouped batches | Individual median | Grouped median |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 49 | 888 | 303 | 8 | 228 ms | 59 ms |
| 256 | 825 | 1,455 | 15 | 896 ms | 94 ms |

## Next step

The edited cage spends much of its remaining time evaluating the locally refined cubic basis. A profile of 4,096 second-order evaluations on the mixed fixture shows 462 calls to the univariate Bernstein evaluator. Measure the cost of grouping samples across knot cells, including normals and one-sided derivatives.

## Reproduce

```sh
OPENBLAS_NUM_THREADS=1 python -W error research/connected-cages/cell_groups.py --audit
python -W error -m unittest discover -s tests
```
