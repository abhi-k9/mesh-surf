# Batched Bernstein restriction for error bounds

[Implementation](../../mesh_surf/_cell_bounds.py) · [Reproduction script](restrictions.py) · [Algebraic tests](../../tests/test_cell_bounds.py) · [Shared seam example](seam_bounds.md#checking-the-face-beside-a-fixed-edge)

## Where the work goes

Each [triangle](tessellation_bounds.md) or [trace](seam_bounds.md) intersects a set of native cells. To bound derivatives on a clipped rectangle, the code restricts six homogeneous Bernstein nets. Position, first partials and second partials often require three successive degrees on the same axis. Previously, the code formed a split matrix at each end of each interval, then multiplied them for every distinct degree and interval. A cache works well when narrow strips repeat. At the tightest quintic seam target the changing intervals produced 22,381 cache misses in one profile, and constructing restriction matrices took about 70% of the synchronization time.

## Restrict all degrees together

Let $B^d(x)$ be the row of Bernstein basis values of degree $d$. For a normalized interval $[a,b]$, the desired matrix $R_d$ satisfies

$$
B^d(t) R_d = B^d((1-t)a+tb).
$$

Define $A(z)=1-a+az$ and $C(z)=1-b+bz$. Row $k$ of $R_d$ contains the coefficients in ascending powers of $z$ of

$$
A(z)^{d-k} C(z)^k.
$$

Indeed, taking the Bernstein combination of these rows gives $((1-t)A(z)+tC(z))^d$. The coefficients are precisely the desired basis values. Each row is nonnegative and sums to one because both factors have these properties. This also preserves the convex hull under restriction.

Start with $R_0=[1]$. Multiplying each row of $R_{d-1}$ by $A$ gives the first $d$ rows. Multiplying its last row by $C$ gives the last row. Each multiplication is a weighted sum of a row and a shifted copy. These calculations run across the whole group of intervals using NumPy. Keep only the degrees needed by the nets and one working degree. The groups already fit in batches of at most 1,024 rectangles. For eight or fewer intervals the implementation keeps the cached split matrices, which help on small groups of repeated strips.

## Validation and cost

The [tests](../../tests/test_cell_bounds.py) check the reproduction identity through degree 12 on random, full, repeated, almost collapsed and endpoint intervals. They also exercise noncontiguous input and batches on either side of the size threshold. The audit compared 7,742 matrices with the cached calculation. The largest absolute coefficient change was $4.44\times10^{-16}$. Rounded estimates can still make different decisions at a tolerance boundary.

The same script interleaves five complete calls to each implementation after a warm-up. These medians used Python 3.12.14, NumPy 2.3.5 and one OpenBLAS thread. The script requires identical mesh vertices, triangle indices, native UVs, chart and region labels and boundary edges. It compares numerical bounds with a floating-point allowance.

| Case | Triangles | Cached | Batched | Cached time / batched time |
| --- | ---: | ---: | ---: | ---: |
| Weighted seam | 178 | 25.15 ms | 26.63 ms | 0.94 |
| Bowl with hole | 661 | 54.03 ms | 24.00 ms | 2.25 |
| Local handle edit | 984 | 486.83 ms | 461.50 ms | 1.05 |
| Quintic seam | 5,918 | 629.15 ms | 236.11 ms | 2.66 |

The gain depends on the number of distinct intervals. The small weighted case took 1.48 ms longer in this run. For the local edit, the cost of many small cell overlaps and interval quotient operations dominates. Timings vary with load.

## Next step

Measure the cost of grouping small, compatible overlaps across native cells on edited cages. Preserve each cell's coordinate frame, weight floor and one-sided derivative intervals. Use edited mixed triangle and quad cages to check the bounds and the cost of grouping before changing that path.

## Reproduce

Run from the repository root with the package installed.

```sh
OPENBLAS_NUM_THREADS=1 python -W error -m unittest discover -s tests
OPENBLAS_NUM_THREADS=1 python -W error research/connected-cages/restrictions.py --audit
OPENBLAS_NUM_THREADS=1 python -W error research/connected-cages/seam_bounds.py --audit
OPENBLAS_NUM_THREADS=1 python -W error research/connected-cages/tessellation_bounds.py --audit
```
