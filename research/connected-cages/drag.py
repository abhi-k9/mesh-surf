"""Check compact normal drags against a fresh dense minimum-norm solve."""

import argparse
from statistics import median
from time import perf_counter

import numpy as np
from verify import cube

from mesh_surf import PointEditor, SplineMesh


def milliseconds(action, n):
    times = []
    for _ in range(5):
        start = perf_counter()
        for _ in range(n):
            action()
        times.append(1e3 * (perf_counter() - start) / n)
    return median(times)


def audit():
    s = SplineMesh(*cube(), weights=np.linspace(0.8, 1.2, 8), corner_rule="g2")
    s.insert_segment(0, "u", 0.47)
    s.insert_segment(0, "v", 0.53)
    ids = sorted(s.chart_knots(0))
    sites = [(0, x, y) for x in np.linspace(0.39, 0.61, 4) for y in np.linspace(0.39, 0.61, 4)]
    distances = np.zeros(16)
    distances[[5, 6, 9, 10]] = [0.01, 0.012, 0.015, 0.009]
    normals = np.array([s.normal(*site) for site in sites])
    requested = distances[:, None] * normals
    old = np.array([s.point(*site) for site in sites])
    rows = [s.basis(*site) for site in sites]
    matrix = np.array([[row.get(i, 0) for i in ids] for row in rows])
    reference, _, rank, _ = np.linalg.lstsq(matrix, requested, rcond=None)
    editor = PointEditor(s, sites, controls=ids)
    p = editor.plan_normal(distances)
    assert p.rank == rank == len(sites)
    assert p.residual < 1e-13
    motion = dict(p.motions)
    diff = abs(reference - np.array([motion.get(i, (0, 0, 0)) for i in ids])).max()
    assert diff < 1e-12

    def fresh():
        return PointEditor(s, sites, controls=ids).plan_normal(distances)

    a = milliseconds(fresh, 3)
    b = milliseconds(lambda: editor.plan_normal(distances), 40)
    u, v = np.mgrid[0:1:65j, 0:1:65j]
    remote = s.point(1, u, v)
    local = s.point(0, u, v)
    bound = p.position_bound()
    p.apply(max_residual=1e-13, max_deviation=bound)
    observed = np.array([s.point(*site) for site in sites]) - old
    assert abs(observed - requested).max() < 1e-13
    assert np.array_equal(remote, s.point(1, u, v))
    peak = np.linalg.norm(local - s.point(0, u, v), axis=2).max()
    assert 0 < peak <= bound < p.deviation_bound
    print("cell bound", bound)
    print("sites", len(sites), "controls", len(ids), "rank", rank)
    print(
        "motion error",
        diff,
        "residual",
        p.residual,
        "sampled peak",
        peak,
        "bound",
        p.deviation_bound,
    )
    print(f"fresh {a:.3f} ms, cached {b:.3f} ms, ratio {a / b:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    if parser.parse_args().audit:
        audit()
    else:
        parser.print_help()
