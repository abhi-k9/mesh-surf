"""Measure edits and repeated samples on the same cage with two installed versions."""

import platform
from statistics import median
from time import perf_counter

import numpy as np

from mesh_surf import SplinePanel


def make_panel(n):
    t = np.linspace(0.0, 1.0, n + 3)
    u, v = np.meshgrid(t, t, indexing="ij")
    return SplinePanel(
        np.stack((u, v, 0.2 * np.sin(5 * u) * np.cos(7 * v)), axis=-1), weights=1 + u * v
    )


def measure(op, repetitions=7):
    op()
    values = []
    for _ in range(repetitions):
        start = perf_counter()
        op()
        values.append(perf_counter() - start)
    return round(1000 * median(values), 3)


def benchmarks(n):
    s = make_panel(n)
    u, v = np.random.default_rng(407).uniform(size=(2, 10000))
    h = 1 / n
    x = 0.5 + h / 2
    lo, hi = 0.5 - 2 * h, 0.5 + 2 * h
    insert = measure(lambda: s.plan_segment("u", x, lo, hi))
    change = s.edit_segment("u", x, lo, hi)
    influence = s.basis(x, 0.5)
    i = max(influence, key=influence.get)
    pos = s.control_points[i]

    def drag():
        s.set_control_point(i, pos + [0, 0, 0.001])
        s.normal(x, 0.5)

    print(
        n,
        "spans per axis,",
        len(s.cells),
        "cells,",
        len(change.created) - len(change.retired),
        "added controls,",
        len(change.affected_cells),
        "affected cells",
    )
    for query in (s.point, s.normal, s.derivatives):
        print(query.__name__, measure(lambda query=query: query(u, v)))
    print("drag and one normal", measure(drag, 51))
    print("preview local insertion", insert)
    s.edit_segment("u", 0.5, 0, 1, continuity=0)
    print(
        "preview full C2 restoration",
        measure(lambda: s.plan_segment("u", 0.5, 0, 1, continuity=2), 3),
    )


def skinny():
    u, v = np.meshgrid(np.arange(11), np.arange(11), indexing="ij")
    for width in (1e-4, 1e-7, 1e-10, 1e-13):
        s = SplinePanel(np.stack((u, v, np.sin(u)), axis=-1))
        t = 0.5 + width / 2
        ref = s.derivatives(t, 0.49)
        s.edit_segment("u", 0.5 + width, 0.25, 0.75)
        jet = s.derivatives(t, 0.49)
        print(
            width,
            "du, duu error",
            np.linalg.norm(ref.du - jet.du),
            np.linalg.norm(ref.duu - jet.duu),
        )


if __name__ == "__main__":
    print("Python", platform.python_version(), "NumPy", np.__version__, "warm median ms")
    skinny()
    for count in (8, 32):
        benchmarks(count)
