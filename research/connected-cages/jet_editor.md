# Editing a point and its derivatives together

`JetEditor(surface, constraints, controls=None, stiffness=None)` prepares one or more `JetConstraint(site, component, side)` objects. Each specifies `point`, `du`, `dv`, `duu`, `duv` or `dvv` in native parameters. The default is `point` on side `"++"`. A panel site is `(u,v)`. A connected cage site is `(chart,u,v)`. Both surface types use the same fixed positive weights throughout an edit.

Pass one XYZ target per constraint to `editor.plan` in order. With `relative=True` each target specifies a change to the corresponding derivative, so a zero vector fixes that quantity. All quantities are linear in the control positions. The weighted minimum-motion solver uses [rational basis derivatives](basis.md). The returned preview supports the same [motion checks](motion.md) as a point drag.
