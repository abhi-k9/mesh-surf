# Single-level extraction around an extraordinary vertex

This experiment uses the CAD design basis of Wei and colleagues on uniform, uncreased, isolated interior quad fans. One basis function corresponds to each original cage vertex. The output is a fixed collection of bicubic Bézier extraction matrices. A valence-three fan needs 12 polynomial cells for its three central faces. A valence-five fan needs 20 for its five faces. [Construction, §2.4.1, equations 4–22](https://arxiv.org/abs/2103.05726)

The script builds one exterior ring to supply regular neighbors, constructs the initial face/edge/vertex ordinates, splits each central face once, applies the nonnegative circulant D-patch smoothing matrix, and recomputes the shared ordinates. It operates on unit coordinate vectors, so the seam and partition checks apply to every control geometry for these two topologies.

Run `python research/unstructured-fans/probe.py` from the repository root. It checks:

- Nonnegative extraction coefficients and partition of unity on every extracted cell.
- Equality of the two cubic edge traces and oriented transverse derivative traces by comparing their Bernstein coefficients. Checks cover entire radial and internal edges.
- Zero first derivatives at the central parameter corner and a rank-two span of the leading spoke stencils. On the nonplanar fixture, sector normals obtained from these stencils agree to within 1e-12. An ordinary cross product of first derivatives at this corner would be zero.

**Design consequence.** Fixed-size evaluation with a positive vertex basis is feasible at these isolated extraordinary points. A supported free-topology editor still needs validated transition operators for knot insertion and continuity edits at irregular faces, adjacent extraordinary points, boundary-adjacent fans and terminating creases. The experiment establishes extraction on these two open neighborhoods. The public `SplinePanel` API uses the flat LR basis on a rectangular chart.
