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

## Next step

Rational spline panels still produce one group per knot rectangle. Batch those cells while retaining the local scale for each rectangle, especially on panels with strongly varying weights or distant coordinates.

## Reproduce

```sh
OPENBLAS_NUM_THREADS=1 python -W error research/connected-cages/cell_groups.py --audit
python -W error -m unittest discover -s tests
```
