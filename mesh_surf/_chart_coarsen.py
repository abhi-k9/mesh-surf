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
