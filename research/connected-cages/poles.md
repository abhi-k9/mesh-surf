# Checking injectivity at cubic poles

Write a rational cell as X/W with W positive. Its u partial has
numerator W X_u − X W_u. Grouping equal Bernstein indices in the
antisymmetric products gives degree (2p−2, 2q). For u indices i > k,
the chord is X_i W_k − X_k W_i and its coefficient includes i−k.
The v index is the sum of the two original v indices.

The four repeated controls next to an extraordinary vertex give exact
zero terms. Removing them from a directional test is safe only if each
parameter line used to form a chord still has positive projected length.
Require at least one nonzero coefficient on each parallel boundary.
The positive interior Bernstein functions then cover every interior line.
Reject unexplained zero sums and directions too small for the numerical
padding. This is a sufficient floating-point test.

A control move with fixed weights makes each tangent affine in time.
A separating functional positive on every live generator at both ends
has a positive integral on each nontrivial monotone chord throughout the
drag. This condition tests injectivity independently of differential
regularity. It does not assign an ordinary Jacobian at a singular pole.

Run `python research/connected-cages/poles.py --audit` with the package installed to exercise valences 3, 5, 6, 7, 8 and 12. Each weighted fan receives a small central drag and a separate move that collapses midway. With only the directional chord test, the small edit remains undecided on fans of valence 6 and above at depth two.

For a pair sharing an edge, use a path that first reaches the edge,
then follows the edge, then goes into the second chart. Only derivatives
on the edge need to qualify for the middle segment. For a pair sharing
only a vertex, test all rational position rays from that vertex. The
combined tests resolve the small edits in all six weighted fan cases.
Neither test allows coincident sites away from the intrinsic join.
