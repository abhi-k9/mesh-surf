"""Compare first-order surface frames with separate derivative and normal calls."""

import argparse
from statistics import median
from time import perf_counter

import numpy as np
from cell_groups import mixed, panel


def audit():
    mesh = mixed()
    grid = panel(10)
    uv = np.random.default_rng(154).uniform(0.25, 0.75, (2, 4096))
    for name, s, args in (
        ("panel", grid.surface, tuple(uv)),
        ("chart", mesh.surface, (2, *uv)),
        ("trim", mesh, (2, *uv)),
    ):

        def separate(s=s, args=args):
            return (*s.derivatives(*args)[:3], s.normal(*args))

        def combined(s=s, args=args):
            return s.frame(*args)

        expected = separate()
        result = combined()
        np.testing.assert_allclose(result, expected, atol=2e-12, rtol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(result.normal, axis=1), 1, atol=1e-13, rtol=0)
        methods = (separate, combined)
        times = {m: [] for m in methods}
        for i in range(7):
            for m in methods[:: 1 if i % 2 == 0 else -1]:
                start = perf_counter()
                m()
                times[m].append(1000 * (perf_counter() - start))
        print(
            f"{name}  separate {median(times[separate]):.3f} ms "
            f"combined {median(times[combined]):.3f} ms  max change {np.max(np.abs(np.asarray(result) - expected)):.4g}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    if parser.parse_args().audit:
        audit()
    else:
        parser.print_help()
