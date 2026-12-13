"""Compare batched restriction with the previous cached two-split calculation."""

import argparse
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
from seam_bounds import quintic
from sync import pair, wall
from trim import bowl, detail

from mesh_surf import _cell_bounds, synchronize_trims


def scalar(sizes, spans):
    return {m: np.stack([_cell_bounds._matrix(m, a, b) for a, b in spans]) for m in sizes}


def matrices():
    rng = np.random.default_rng(110)
    worst = 0.0
    count = 0
    for n in (1, 8, 9, 64, 1024):
        spans = np.sort(rng.random((n, 2)), axis=1)
        spans[::4] = [0.25, 0.75]
        sizes = {1, 2, 3, 4, 5, 6, 9}
        expected = scalar(sizes, spans)
        for m, actual in _cell_bounds._transforms(sizes, spans).items():
            worst = max(worst, abs(expected[m] - actual).max())
            assert (actual >= 0).all()
            count += n
            np.testing.assert_allclose(actual.sum(axis=2), 1, atol=3e-15, rtol=0)
    assert worst < 3e-15
    print(f"Checked {count} matrices  max absolute change {worst:.4g}")


def compare(name, run):
    def call(method):
        with patch.object(_cell_bounds, "_transforms", method):
            start = perf_counter()
            meshes = run()
            return meshes, (perf_counter() - start) * 1000

    old, new = scalar, _cell_bounds._transforms
    reference, _ = call(old)
    current, _ = call(new)
    for a, b in zip(reference, current, strict=True):
        assert not a.truncated and not b.truncated
        for key in ("vertices", "triangles", "charts", "regions", "uv", "boundary_edges"):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
        np.testing.assert_allclose(a.error_bounds, b.error_bounds, rtol=2e-12, atol=1e-14)
    times = {old: [], new: []}
    for i in range(5):
        for method in (old, new) if i % 2 == 0 else (new, old):
            _, ms = call(method)
            times[method].append(ms)
    a, b = median(times[old]), median(times[new])
    count = sum(len(m.triangles) for m in current)
    print(f"{name}  {count} triangles  cached {a:.2f} ms  batched {b:.2f} ms  ratio {a / b:.2f}")


def audit():
    matrices()

    def sync(views, gap, chord):
        report = synchronize_trims(*views, gap_tolerance=gap, chord_tolerance=chord, bounded=True)
        assert not report.issues
        return report.first, report.second

    small, _ = wall(3)
    large, _ = pair(quintic(False), quintic(True), ((0.2, 0.1), (0.2, 0.7)))
    hole, edit = bowl(), detail()
    compare("Weighted seam", lambda: sync(small, 0.004533, 0.02))
    compare("Bowl with hole", lambda: (hole.tessellate(chord_tolerance=0.005, bounded=True),))
    compare("Local edit", lambda: (edit.tessellate(chord_tolerance=0.003, bounded=True),))
    compare("Quintic seam", lambda: sync(large, 0.0001, 0.0001))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    if parser.parse_args().audit:
        audit()
    else:
        parser.print_help()
