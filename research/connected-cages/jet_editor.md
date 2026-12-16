# Editing a point and its derivatives together

`JetEditor(surface, constraints, controls=None, stiffness=None)` prepares one or more `JetConstraint(site, component, side)` objects. Each specifies `point`, `du`, `dv`, `duu`, `duv` or `dvv` in native parameters. The default is `point` on side `"++"`. A panel site is `(u,v)`. A connected cage site is `(chart,u,v)`. Both surface types use the same fixed positive weights throughout an edit.

Pass one XYZ target per constraint to `editor.plan` in order. With `relative=True` each target specifies a change to the corresponding derivative, so a zero vector fixes that quantity. All quantities are linear in the control positions. The weighted minimum-motion solver uses [rational basis derivatives](basis.md). The returned preview supports the same [motion checks](motion.md) as a point drag.

`move.residuals` reports one Euclidean miss per constraint, in the order supplied. Use `move.apply(max_residual=[...])` for separate limits. Positions use model units, first derivatives use distance per parameter unit and second derivatives use distance per product of parameter units. A scalar limit applies to every row.

Inspect the full proposed differential state with `move.derivatives(*site)`, `move.shape_operator(*site)` or `move.principal_curvatures(*site)`. These support parameter arrays and one-sided derivatives. They evaluate the endpoint at the requested parameters. The motion guard bounds area and normal rotation, leaving curvature to be checked separately.

## Preserve a frame during translation

Use `editor = SiteEditor(surface, site, order=2, controls=ids)` and `move = editor.plan_offset([0, 0, 0.001])`. The default order 1 preserves the two tangents. Order 2 fixes all five partials, including the local shape operator at a regular point. These constraints concern one site. Neighbors still respond to the changed controls.

`editor.plan_rotation(axis, angle)` rotates the constrained tangent vectors in world coordinates about a fixed point. Use radians and a nonzero XYZ axis. Order 2 rotates all five partials together, preserving signed principal curvatures at the endpoint. Intermediate controls follow straight segments, so the motion check remains useful even for a rigid target frame.

`editor.plan_normal(direction)` aligns a regular normal with a nonzero XYZ direction by the shortest frame rotation. It keeps both tangent lengths and their mutual angle. An exact reversal uses the first tangent as the rotation axis. The straight interpolation to such a reversal collapses a tangent and fails the motion check.

## Prescribe local curvature

For order 2, `editor.plan_curvature([[a, b], [b, c]])` sets the signed curvature form in the orthonormal frame made from the unit u tangent and the normal crossed with that tangent. Entries have inverse distance units. The native parameter axes may have unequal scales and need not be perpendicular. Transforming the form into native coordinates gives the desired normal components of the three second partials. The point, both tangents and the tangential components of these second partials stay fixed.

`editor.plan_principal(k1, k2, direction=d)` puts the first signed curvature along the tangent projection of the XYZ direction `d`. Omit it to use the first chart tangent. Equal curvatures are independent of direction. The query `principal_curvatures` always reports the two values in ascending order.

Pass extra `JetConstraint` objects as `pins` to `SiteEditor` to preserve positions or derivatives at other sites. Each planner automatically fixes those rows, including the general `plan` method. Residuals list the chosen site's point and partials first, then the supplied pins.

## What changes between constraints

Run `OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python research/connected-cages/jet_editor.py --audit`. The target is a 0.001 normal offset on a triangle chart next to a quad, with 26 available compact handles. The optional pin is at (0.61, 0.39) on the same chart.

| Constraints | Normal turn in radians | Largest change in a shape operator entry | Neighbor drift | Upper position bound |
| --- | ---: | ---: | ---: | ---: |
| Position | 0.01636 | 3.250 | 5.23e-8 | 0.001325 |
| Position and tangents | < 1e-12 | 2.755 | 1.27e-7 | 0.001299 |
| Complete second order | < 1e-12 | < 1e-10 | 2.37e-6 | 0.001272 |
| Second order and pin | < 1e-12 | < 1e-10 | < 1e-13 | 0.001272 |

Fixing the tangent plane alone leaves curvature free. Locking all derivatives through second order increases drift at this nearby site. Adding a pin suppresses that drift while keeping a comparable global position bound. This is one weighted example. A denser set of pins may exhaust independent degrees of freedom.

Mix `ControlConstraint(control_id)` with `JetConstraint` rows to prescribe handle motion while other available controls compensate for a fixed surface frame. Both accept absolute or relative XYZ requests. Supplying only the directly moved controls to `controls` can make the requested compensation impossible.

Consistency checks use separate XYZ scales within each independent solve. For instance, a large vertical movement cannot hide two conflicting small horizontal requests at a duplicate site. Use the per-row physical residual limits as well when requests along one axis differ greatly in magnitude.
