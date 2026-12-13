# Checking a control drag

At any native site, `move.normal_rotation(*site, side="++")` returns the smaller oriented-normal separation in radians from zero to π. The angle uses the cross product and dot product to resolve both tiny turns and reversals. Use both one-sided limits at a crease. An undefined normal raises `ValueError`. This query compares the endpoints at the supplied sites. A regular endpoint alone cannot establish a regular path.
