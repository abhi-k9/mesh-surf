# Dragging a refined rational chart

Run `OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python research/connected-cages/drag.py --audit`. The test uses a weighted G² cube and 36 compact cubic controls. On a four by four grid of sites, four interior samples move along their normals by 0.009 to 0.015 model units. Twelve samples around them stay pinned.

## Why one solve works

At fixed positive weights the surface is linear in the control positions. Let $A_{ji}=R_i(x_j)$ contain the rational basis at each site, restricted to movable controls. Write $D$ for the requested displacements, with a zero row for each pin. For positive diagonal stiffness $K$, solve

$$
\min_{\Delta P}\|K^{1/2}\Delta P\|_F^2,\qquad A\Delta P=D.
$$

The editor splits independent components of the sparse influence map and rescales each row of $AK^{-1/2}$ and the corresponding target together. One equation has a closed form. Multiple equations use a thin SVD with a rank threshold of the largest singular value times machine epsilon and the larger matrix dimension. For compatible constraints the minimum-norm solution in scaled variables gives the minimum-cost control update. After rejecting inconsistent scaled equations, the editor reports the largest Euclidean residual from the rounded control updates. Inspect that residual and control travel for nearly coincident sites.

## Findings

All 16 constraints were independent. The largest component difference from a separate unscaled NumPy least-squares solve was $2.3\times10^{-16}$ or less in the reference run. The neighboring chart stayed bitwise identical on a 65 by 65 grid. The largest sampled surface displacement on the edited chart was 0.01809. The largest control displacement was 0.13680. The latter is a conservative upper bound because the rational influences form a convex combination. Pins constrain individual samples and can leave larger excursions between them.

On the development machine a fresh preview took about 13 ms and a repeated one about 1.2 ms. The script measures five batches and prints medians. It tests geometry and numerical agreement without imposing a machine-dependent timing threshold. The prepared editor retains dense matrices per connected component. A single large group of mutually coupled sites can be expensive.

## A tighter displacement limit for compact edits

Applying the [signed cell bound](chart_edits.md) to the motion field reduces the upper bound from 0.13680 to 0.02305 in this case. Since the weights remain fixed, the numerator consists only of weighted position changes. For each affected cell take the largest norm of the extracted motion coefficients divided by the corresponding lower bounds on the denominator. Combine charts by taking the maximum. A move involving shared controls uses the full displacement field over incident charts. The implementation keeps the smaller of its coefficient enclosure and the control travel bound. The additional cell work runs only when requested. Like the knot-removal bound, this is a floating-point position estimate without directed rounding.
