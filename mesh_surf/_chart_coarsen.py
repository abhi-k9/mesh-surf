"""Invert a compact cubic split without storing the refinement history."""

import numpy as np

from ._chart import _KNOTS, ChartBasis
from ._coarsen import _fit_blocks
from ._lr import Layout, RefinementError, minimum_order


def fit_chart(old, mesh, line, values, next_id):
    """Fit only the changed columns, keeping unaffected handles in place."""
    if not line.multiplicity and line.value in _KNOTS:
        raise RefinementError("the simple profile knots must remain")
    fine = old.layout.mesh
    if line.multiplicity > minimum_order(fine.lines[line.axis, line.value], line.start, line.end):
        raise RefinementError("separate increasing and decreasing multiplicity into two edits")

    initial = ChartBasis.initial()
    factors = mesh.split(initial.layout.factors)
    layout = Layout(mesh, factors, (3, 3), previous=old.layout)
    if any(len(keys) != 16 for keys in layout.support):
        raise RefinementError("smoothing would violate the bicubic support limit")
    layout.check_continuity(line)
    scales = mesh.split(initial.scales)
    refined = fine.split(scales)
    if refined.keys() != old.scales.keys() or any(
        not np.isclose(s, old.scales[k], rtol=1e-13, atol=0) for k, s in refined.items()
    ):
        raise RefinementError("the detail spaces are not nested")

    ids = {k: old.ids[k] for k, s in scales.items() if old.scales.get(k) == s}
    target = {k: s * values[old.ids[k]] for k, s in old.scales.items() if k not in ids}
    columns = {k: fine.split({k: s}) for k, s in scales.items() if k not in ids}
    created = {}
    for k, h in _fit_blocks(columns, target):
        ids[k] = next_id
        created[next_id] = h
        next_id += 1
    return ChartBasis(layout, scales, ids), created


def fit_center(detail, values, next_id):
    """Invert the expansion of one central profile in a single fit."""
    old = detail.lr
    target = {k: old.scales[k] * values[i] for k, i in old.ids.items()}
    _, h = next(_fit_blocks({next_id: old.scales}, target))
    return {next_id: h}


def chart_error(detail, candidate, created, values, controls):
    """Enclose the rational difference on the whole chart in the old basis."""
    old = detail.lr
    cage = np.array([values[i] for i in controls])
    hull = cage[:, :3] / cage[:, 3:]
    before = np.array([values[i] for i in old.ids.values()])
    if candidate is None:
        after = np.broadcast_to(next(iter(created.values())), before.shape)
    else:
        data = {
            k: candidate.scales[k] * created.get(i, values.get(i)) for k, i in candidate.ids.items()
        }
        fine = old.layout.mesh.split(data)
        after = np.array([fine[k] / old.scales[k] for k in old.ids])
    delta = after - before
    # The rational difference is a convex combination with the NEW weights
    # of (delta_xyz - X_old * delta_w) / w_new. Other controls contribute zero.
    lo, hi = hull.min(axis=0), hull.max(axis=0)
    residual = np.maximum(*(np.abs(delta[:, :3] - x * delta[:, 3:]) for x in (lo, hi)))
    # Sum of all nonrational detail influences is at most gain. Reserve
    # the rest of the denominator for unchanged controls, even at the peak.
    floor = min(values[i][3] for i in controls.difference(detail.handles))
    gain = detail.gain
    denominator = (1 - gain) * floor + gain * after[:, 3:]
    bound = float(np.hypot.reduce(gain * residual / denominator, axis=1).max())
    if not np.isfinite(bound) or np.any(after[:, 3] <= 0):
        raise RefinementError("could not bound the change in surface position")
    bound = _cell_bound(detail, delta, after, floor, bound, lo, hi)
    slack = 128 * np.finfo(float).eps * np.max(hi - lo)
    return bound, max(0.0, bound - slack)


def compact_motion_bound(surface, updates, fallback):
    """Bound fixed-weight moves when only compact chart functions change."""
    changes = dict(updates)
    charts = {f for i in changes for f in surface.control_charts(i)}
    bound = 0.0
    for f in charts:
        detail = surface._chart_detail(f)
        if detail is None or detail.lr is None:
            return fallback
        ids = detail.lr.ids.values()
        before = np.array([surface._values[i] for i in ids])
        after = np.array([changes.pop(i, surface._values[i]) for i in ids])
        other = surface._chart_controls(f).difference(detail.handles)
        floor = min(surface._values[i][3] for i in other)
        bound = max(bound, _cell_bound(detail, after - before, after, floor, fallback))
    # A shared or noncompact control may have moved as well.
    return fallback if changes else bound


def _cell_bound(detail, delta, after, floor, bound, lo=None, hi=None):
    old = detail.lr
    gain = detail.gain
    # Combine the signed residuals before taking absolute values. On a
    # detail cell the profile and its weight contribution are bicubic.
    # Their Bernstein coefficients enclose the ratio when the denominator
    # coefficients are positive, even for a reparameterized corner sector.
    rows = dict(zip(old.ids, range(len(delta))))
    touched = {i for k, r in rows.items() if np.any(delta[r]) for i in old.layout.incident(k)}
    local = 0.0
    for i in touched:
        keys = old._keys(i)
        take = [rows[k] for k in keys]
        basis = gain * old._matrix(i, keys, 0, 0).T
        d = basis @ delta[take]
        w = floor * (1 - basis.sum(axis=1, keepdims=True)) + basis @ after[take, 3:]
        if np.any(w <= 0) or not np.isfinite(w).all():
            local = bound
            break
        if lo is None:
            r = d[:, :3]
        else:
            r = np.maximum(*(np.abs(d[:, :3] - x * d[:, 3:]) for x in (lo, hi)))
        value = float(np.hypot.reduce(r / w, axis=1).max())
        if not np.isfinite(value):
            return bound
        local = max(local, value)
    return min(bound, local)
