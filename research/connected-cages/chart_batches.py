"""Cross-check batch and cellwise jets on the edited mixed-cage fixture."""

import argparse
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
from cell_groups import mixed

from mesh_surf._bezier import bernstein, tensor_field
from mesh_surf._chart import ChartBasis


def cellwise(self, fields, u, v, values, order, side, detail):
    """Reference with separate bases and tensor products in each local cell."""
    rows = np.flatnonzero((u > 0.25) & (u < 0.75) & (v > 0.25) & (v < 0.75))
    if not len(rows):
        return
    layout = self.layout
    ids = layout.index.locate(u[rows], v[rows], side, layout.mesh.domain)
    permutation = np.argsort(ids, kind="stable")
    origin = detail.blend(values)
    for group in np.split(permutation, np.flatnonzero(np.diff(ids[permutation])) + 1):
        selected = rows[group]
        i = ids[group[0]]
        a, b, c, d = layout.mesh.cells[i]
        x = (u[selected] - a) / (b - a)
        y = (v[selected] - c) / (d - c)
        bu = [bernstein(x, 3 - j) for j in range(order + 1)]
        bv = [bernstein(y, 3 - j) for j in range(order + 1)]
        for (du, dv), net in self.field_nets(i, fields, values, origin, detail.gain):
            fields[du, dv][selected] += tensor_field(bu[du], bv[dv], net)


def compare(method, uv):
    def run(algorithm):
        with patch.object(ChartBasis, "add_fields", algorithm):
            t = perf_counter()
            value = method(2, *uv)
            return value, 1000 * (perf_counter() - t)

    algorithms = (cellwise, ChartBasis.add_fields)
    times = {a: [] for a in algorithms}
    ref, _ = run(cellwise)
    test, _ = run(ChartBasis.add_fields)
    delta = np.max(np.abs(np.asarray(ref) - test))
    np.testing.assert_allclose(ref, test, rtol=1e-12, atol=1e-12)
    for i in range(5):
        for a in algorithms[:: 1 if i % 2 == 0 else -1]:
            times[a].append(run(a)[1])
    print(
        f"{method.__name__} {uv.shape[1]}  median ms "
        f"{[round(median(times[a]), 3) for a in algorithms]}  max change {delta:.4g}"
    )


def reuse():
    s = mixed().surface
    chart = 2
    lr = s._details["chart", chart].lr
    uv = np.random.default_rng(81).uniform(0.26, 0.74, (2, 4096))
    for method in (s.point, s.normal, s.derivatives):
        lr._nets.clear()
        expected = method(chart, *uv)
        times = {False: [], True: []}
        for _ in range(7):
            for warm in (False, True):
                if not warm:
                    lr._nets.clear()
                start = perf_counter()
                actual = method(chart, *uv)
                times[warm].append(1000 * (perf_counter() - start))
                np.testing.assert_array_equal(actual, expected)
        storage = sum(n.nbytes for nets in lr._nets.values() for n in nets.values())
        print(
            f"{method.__name__} correction arrays {storage} bytes "
            f"cold {median(times[False]):.3f} ms warm {median(times[True]):.3f} ms"
        )
    h = max(lr.ids.values(), key=lambda k: s.basis(chart, 0.625, 0.5).get(k, 0))
    n = len(lr._nets)
    s.set_weight(h, 1.25)
    print(f"One weight change retained {len(lr._nets)} of {n} cells")
    changed = s.derivatives(chart, *uv)
    lr._nets.clear()
    np.testing.assert_array_equal(changed, s.derivatives(chart, *uv))


def audit():
    s = mixed().surface
    rng = np.random.default_rng(448)
    for n in (1, 32, 4096, 32768):
        uv = rng.uniform(0.26, 0.74, (2, n))
        for method in (s.point, s.normal, s.derivatives):
            compare(method, uv)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    if parser.parse_args().audit:
        audit()
        reuse()
    else:
        parser.print_help()
