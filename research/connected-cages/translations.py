"""Test and time repeated translations of selected rational controls."""

import argparse
from statistics import median
from time import perf_counter

import numpy as np
from drags import panel
from nested import example

from mesh_surf import InfluenceField


def regions():
    rng = np.random.default_rng(27)
    samples = 0
    for n in (6, 10, 14):
        s = panel(n)
        for _ in range(5):
            field = InfluenceField(s, rng.choice(n * n, 3, replace=False))
            m = field.plan_translation(rng.uniform(-0.1, 0.1, 3))
            r = m.check_motion(keep_regions=True, min_stretch=0.85, max_stretch=1.15, max_depth=1)
            boxes = np.asarray([x.bounds for x in r.regions])
            a, b = boxes[:, ::2].T[..., None], boxes[:, 1::2].T[..., None]
            sites = a + (b - a) * rng.random((2, len(boxes), 12))
            for t in (0.2, 0.5, 0.8, 1.0):
                data = m.deformation(*sites, fraction=t)
                samples += data.min_stretch.size
                for measured, key in (
                    (data.min_stretch, "stretch_lower"),
                    (data.max_stretch, "stretch_upper"),
                    (data.area_ratio, "area_upper"),
                    (data.area_ratio, "area_lower"),
                ):
                    bounds = np.array([getattr(x, key) for x in r.regions])[:, None]
                    error = (measured - bounds) * (1 if key.endswith("upper") else -1)
                    assert np.all(error <= 1e-12), (key, error.max())
    print(samples, "regional comparisons per quantity")


def triangle():
    mesh, handle = example(3)
    field = InfluenceField(mesh, [1, handle])
    d = np.random.default_rng(7).normal(size=(8, 3)) * 0.001
    u, v = np.mgrid[0.77:1:13j, 0.81:1:17j]
    for chart in (4, 5, 6):
        args = chart, u, v
        sites = field.translation_sites(*args, allow_poles=True)
        r = sites.response(d)
        stretch = sites.deformation(d)
        for j, vector in enumerate(d):
            move = field.plan_translation(vector)
            trial = move.deformation(*args, allow_poles=True)
            np.testing.assert_allclose(r.normal[j], move.normal(*args), atol=1e-10, rtol=0)
            np.testing.assert_allclose(r.area_ratio[j], trial.area_ratio, atol=1e-10, rtol=0)
            np.testing.assert_allclose(
                stretch.max_stretch[j], trial.max_stretch, atol=1e-10, rtol=0
            )
    print(3 * len(d) * u.size, "weighted triangle samples")


def blind_spot():
    s = panel(10)
    field = InfluenceField(s, [55])
    sites = field.translation_sites(0.0, 0.0)
    d = [0.0, 0.0, 2.0]
    assert sites.limiting_fraction(d, max_angle=0.1) == 1
    result = sites.limit_motion(d, max_angle=0.1, steps=8, max_depth=1)
    assert result.check.covers(result.move) and result.check.clear
    assert 0 < result.fraction < 1
    print("guarded fraction", result.fraction, "with no sample in the moving region")


def audit():
    blind_spot()
    regions()
    triangle()


def benchmark():
    """Report median wall times separately from the audit assertions."""
    s, handle = example(3)
    field = InfluenceField(s, [1, handle])
    trials = np.random.default_rng(12).normal(size=(8, 3)) * 0.001
    for n in (16, 32, 64):
        site = 4, *np.mgrid[0.77 : 0.999 : complex(0, n), 0.81 : 0.999 : complex(0, n)]
        prep = []
        elapsed = [[], []]
        field.translation_response(*site, translation=trials[0])
        for i in range(7):
            start = perf_counter()
            p = field.translation_sites(*site)
            prep.append((perf_counter() - start) * 1000)
            for mode in (i % 2, 1 - i % 2):
                start = perf_counter()
                for d in trials:
                    if mode:
                        p.response(d)
                    else:
                        field.translation_response(*site, translation=d)
                elapsed[mode].append((perf_counter() - start) * 1000 / len(trials))
        print(
            f"{n} per axis, prepare {median(prep):.3f} ms, direct {median(elapsed[0]):.3f} ms, prepared {median(elapsed[1]):.3f} ms"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    if args.benchmark:
        benchmark()
    if not args.audit and not args.benchmark:
        parser.print_help()
    if args.audit:
        audit()
