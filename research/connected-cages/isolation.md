# Discovering disconnected intersection curves

[API example](../../README.md#find-disconnected-intersections-and-hidden-loops) · [Isolation test](../../mesh_surf/_isolate.py) · [Search](../../mesh_surf/_intersect.py) · [Tests](../../tests/test_isolation.py) · [Reproduction script](isolation.py)

A plane can cut a single polynomial cell along several curves. Even a perfectly accurate [marcher](tracing.md) cannot follow a component it never reaches. The default [contact search](intersections.md) stops after finding a witness in a pair of boxes. The optional `isolate=True` mode asks whether that pair could contain a second, disconnected intersection.

![Each graph meets the plane in two components. The default search finds the blue one. Isolation also finds the orange one, including a second ring, a hidden circle beside a line, and an arc on the other side of a gap.](isolation.png)

In each plot the coordinates are $x=u$ and $y=v$ on the unit square. A graph $z=f(u,v)$ meets $z=0$ at the zeros of $f$. Define $C(a,b,r)=(u-a)^2+(v-b)^2-r^2$. From left to right the heights are

- $C(0.44,0.52,0.32)\,C(0.44,0.52,0.09)$
- $(u-0.5)\,C(0.78,0.44,0.13)$
- $v-(u-0.41)^2+0.02$

The last curve is a graph over $u$ in the infinite plane. Inside the square it has **two** components because its middle portion lies below $v=0$. Ruling out a closed interior loop is only part of the problem.

## A sufficient condition for one component

Patrikalakis, Maekawa and Cho discuss [border points, interior loops and subdivision](https://web.mit.edu/hyperbook/Patrikalakis-Maekawa-Cho/node109.html) in §5.8.2.3 of *Shape Interrogation for Computer Aided Design and Manufacturing*. We use their distinction between finding starts and tracing arcs. The test here uses bounds on the four parameter directions already available from the spatial search. It does not require solving a separate global system for collinear normals.

Consider a product of two closed parameter rectangles. In its interior write

$$
F(q)=X(u,v)-Y(s,t),\qquad q=(u,v,s,t),\qquad
J=[X_u\ X_v\ {-Y_s}\ {-Y_t}].
$$

For each coordinate $k$, enclose the determinant of the three remaining columns of $J$. This is a scalar triple product of one tangent with the other sheet's unnormalized normal, up to sign. Call a coordinate **strict** when that entire determinant interval excludes zero with a numerical margin.

1. **Local direction.** A single strict coordinate gives rank three throughout the box. The signed minors form a tangent vector to the regular zero set. Its strict component cannot reverse or vanish, so no closed loop can be wholly inside the box.
2. **Order between distinct arcs.** For any two zeros $p,q$ the integral of the Jacobian along the straight segment satisfies
   $$
   \left(\int_0^1 J(p+\lambda(q-p))\,d\lambda\right)(q-p)=0.
   $$
   The same strict signs apply to this averaged Jacobian. The spatial bounds enclose each column after positive scaling by weight and a fixed normalization. An unscaled average is a positive multiple of a weighted average of the enclosed vectors. Each weighted average remains in its column box. Thus the displacement between **any** two distinct zeros has nonzero strict components, with their relative signs fixed. This also orders points on different arcs.
3. **Exit test.** For each coordinate without a strict sign, exclude intersections on both of its boundary faces. Fixing one coordinate restricts a Bézier rectangle to its outer row or column. Use these coefficient boxes, including the interval for the live compact edits, against the full opposite sheet. Test the model axes and available approximate normal directions. Failure to separate leaves a possible exit.
4. **Connectedness.** If at least one coordinate is strict and all possible exits use strict coordinates, there can be at most one connected component. Orient a local arc by increasing one strict coordinate. If a later zero exists, every strict coordinate points toward it, so no active boundary can block forward continuation. Compactness and regularity let the arc continue up to that later coordinate value. Uniqueness at fixed strict coordinate then identifies the two sites. The same argument handles a contact at a box corner.

This is a sufficient condition on the **exact** position equation in a smooth piece with one-sided boundary jets. A positive tolerance thickens that equation into a proximity region with potentially different connectivity. The implementation uses floating-point enclosures with margins. A successful numerical solve provides a sample within tolerance, without a proof of existence or a certified count of global curves.

## Subdivision and boundary solves

The algorithm keeps the normal shared-site checks for self-intersections. Ordinary chart seams cannot seed self-contact. For topologically separate pairs, a witness in a box that passes the test ends the search there. For an ambiguous box, keep any initial witness and continue subdividing. Skip repeated center solves on intermediate ambiguous boxes. At terminal boxes try a bounded solve, then fix each remaining candidate transverse boundary coordinate in turn and solve the three free parameters. Even a successful boundary solve leaves an ambiguous box in `unresolved`. With `max_depth=0`, this recovers both arcs of the reentry example and reports one undecided pair.

Split the piece with the wider normalized tangent intervals first. Within a piece, prioritize directions with varying tangents. An extrusion with a constant derivative along its length can often be split only across its width. Use a split at $15/32$ of a span to avoid repeatedly cutting through roots on symmetry axes. This fraction is a heuristic. Restrict positions and derivatives to the actual child coordinates, including rounded knot values. The temporary boxes never change the control layout.

The `max_pairs` budget counts overlapping box pairs, including children. Each can require several bounded solves. A budget stop sets `truncated`. The unvisited remainder is not enumerated in `unresolved`. Reaching `max_depth`, having no useful split or exhausting representable knot coordinates can leave individual boxes unresolved.

## Results and cost

All five examples below have one cell on each side. The study constructs their Bernstein coefficients by multiplying scalar fields. The tests independently construct graphs by collocation. At depth 8, all expected curves were traced without unresolved pairs or a budget stop. Times are representative medians of five calls to `intersections` alone on Python 3.12 and NumPy 2.3.5 with one OpenBLAS thread.

| Section | Default curves | With isolation | Box pairs checked | Default search | Isolation search |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nested loops | 1 | 2 | 80 | 2.3 ms | 163 ms |
| Line and loop | 1 | 2 | 34 | 1.5 ms | 52 ms |
| Reentry | 1 | 2 | 6 | 2.1 ms | 9.5 ms |
| Two loops of radii 0.15 and 0.011 | 1 | 2 | 55 | 3.2 ms | 93 ms |
| Three lines | 1 | 3 | 7 | 1.6 ms | 11 ms |

Two disjoint circles also survived eight rigid maps and two projective maps with nonuniform weights. In each case both curves made one revolution in native UV, with a largest radial error of $1.53\times10^{-11}$. A separate test added a common quadratic height to both sheets. It recovered three curved arcs in 1,258 box checks. When both sheets bend, independently bounding their tangents can be expensive.

Eight pairs of parallel lines were tested at spacings from 0.1 down to $2\times10^{-5}$. The tightest case required 18 box checks at `tolerance=1e-12` with a depth budget of 22. For the height $(u-0.49999)(u-0.50001)$ the gap between the sheets midway between the roots is only $10^{-10}$. The default contact tolerance of $10^{-8}$ includes that gap. Increasing depth without tightening the tolerance can create many near contacts.

## Practical limits and next work

- Use the default search for quick contact queries. Enable isolation when the goal is to distinguish components. Inspect `unresolved`, `truncated`, trace issues and both endpoint reasons separately.
- Near tangencies, chart singularities, coincident regions and sections on knot lines can defeat strict signs. Small loops can remain below the subdivision budget. A large number of witnesses can belong to the same arc.
- The next step is to localize rank loss inside undecided boxes. Distinguish isolated contact, crossing branches and persistent coincidence before trying to build trim loops. The current tracer stops at these events.

## Reproduce

Run at the repository root with the package installed. Only the figure requires Matplotlib.

```sh
OPENBLAS_NUM_THREADS=1 python -W error -m unittest discover -s tests
OPENBLAS_NUM_THREADS=1 python -W error research/connected-cages/isolation.py --audit
OPENBLAS_NUM_THREADS=1 python research/connected-cages/isolation.py --figure research/connected-cages/isolation.png
```
