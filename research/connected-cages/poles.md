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
