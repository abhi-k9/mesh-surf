# Continuous collision checks for spline edits

The weights and basis stay fixed. For each site the position is the linear
interpolation of its two endpoint positions. The union hull of endpoint
boxes therefore contains the whole motion. Two such hulls can overlap even
when the sites remain far apart at every common instant.

For each coordinate, subtract the upper bound on one sheet from the lower
bound on the other sheet at both endpoints. The interpolant of those two
differences is a lower bound on every signed gap at the same drag fraction.
Intersect the six linear inequalities allowing the requested distance and
roundoff padding. An empty interval excludes the pair. Otherwise the
reported interval encloses possible contact times. Its endpoints need
not be actual contacts. All checks use numerical floating-point bounds.
