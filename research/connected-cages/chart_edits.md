# Reversing local chart refinement

Run `PYTHONPATH=. python research/connected-cages/chart_edits.py --audit`. The script exercises all three corner rules on a weighted cube and a triangle beside a quad. It inserts a short triple knot across four intervals, lowers multiplicity twice and removes the knot. After a second insertion it moves and reweights one new control. This time removal must fail at zero tolerance.

## Fit and bound

Starting from the fixed compact grid, split its 25 active functions at the remaining lines. Refine this candidate to the old grid to obtain a sparse transfer matrix. Each connected component of changed columns gives one homogeneous least-squares problem. Unchanged coefficients keep their IDs. Reject non-nested spaces, rank loss and nonpositive weights. Storage for the next edit depends on the current layout alone.

For a row of the old basis let $(\Delta X_i,\Delta w_i)$ be the homogeneous change after both cages are expressed on this grid. At the old surface position $S$, the numerator of the Euclidean change sums $N_i(\Delta X_i-S\Delta w_i)$. Enclose $S$ in the old chart box. The active detail functions sum to at most their gain $g$. The remaining controls have minimum weight $m>0$. Therefore a bound on the change is

$$
\max_i\frac{g\ \max_{S\in\mathrm{box}}\|\Delta X_i-S\Delta w_i\|}
{(1-g)m+g w'_i}.
$$

This follows by distributing the reserved denominator among the changed rows in proportion to their influence. Zero tolerance allows a numerical residual of 128 machine epsilons times the widest chart control span. The calculation uses floating point without directed rounding.

## Results on a 101 by 101 grid

The largest absolute component error including second derivatives on an exact round trip was below $6\times10^{-14}$. Another chart stayed bitwise unchanged. For the lossy removal the control bound divided by the sampled maximum ranged from 1.80 to 1.87. Sampling checks for mistakes and supplies a lower bound on the true maximum. The analytic position bound does not control normal or curvature changes.

| Cage | Corner rule | Sampled displacement | Control bound | Cell bound |
| --- | --- | ---: | ---: | ---: |
| Cube | cubic | 0.0114674 | 0.0212782 | 0.0143776 |
| Cube | regular | 0.0103487 | 0.0192808 | 0.0130119 |
| Cube | G² | 0.0111310 | 0.0208234 | 0.0140689 |
| Mixed | cubic | 0.0182196 | 0.0328526 | 0.0222593 |
| Mixed | regular | 0.0179252 | 0.0322488 | 0.0218426 |
| Mixed | G² | 0.0184722 | 0.0334318 | 0.0226598 |

The tighter cell bound combines signed homogeneous changes using each affected cell's existing Bézier extraction. For one Bernstein ordinate let $b_i$ be the nonnegative extracted coefficients including gain. The numerator uses $\sum b_i\Delta H_i$ before the box test. The denominator is at least $(1-\sum b_i)m+\sum b_i w'_i$. Positive denominator coefficients bound the ratio by the largest coefficient ratio. This works in compact profile coordinates including remapped corners. The ratio to the sampled maximum falls to 1.22–1.26. The implementation takes the smaller usable bound.
