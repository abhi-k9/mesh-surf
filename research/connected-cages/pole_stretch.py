"""Independent numerical checks for stretch control at a cubic pole."""

from nested import example

from mesh_surf import InfluenceField

LEVELS = (1, 2, 5, 8)
LIMITS = {
    "allow_poles": True,
    "split_profiles": True,
    "min_stretch": 0.95,
    "max_stretch": 1.05,
    "max_boxes": 48,
    "keep_regions": True,
}


def case(level):
    """Shrink displacement with the square of the support radius."""
    s, h = example(level)
    move = InfluenceField(s, [h]).plan_translation([0, 0, 1e-5 * 16.0 ** (1 - level)])
    report = move.check_motion(**LIMITS)
    assert report.clear and report.boxes_checked == 48 and len(report.regions) == 48
    assert 0.95 <= report.stretch_lower <= 1 <= report.stretch_upper <= 1.05
    return s, move, report


def sample_leaves(s, move, report):
    """Compare every leaf against physical stretches from the two native Jacobians."""
    import numpy as np

    rng = np.random.default_rng(1201)
    fractions = np.linspace(0.0, 1.0, 9)[:, None, None, None]
    count = 0
    for chart in sorted({r.chart for r in report.regions}):
        leaves = [r for r in report.regions if r.chart == chart]
        a, b, c, d = np.asarray([r.bounds for r in leaves]).T[:, :, None]
        u = a + (b - a) * rng.random((len(a), 32))
        v = c + (d - c) * rng.random(u.shape)
        base = s.derivatives(chart, u, v)
        delta = move.offset_derivatives(chart, u, v)
        J = np.stack((base.du, base.dv), axis=-1).reshape(-1, 3, 2)
        D = np.stack((delta.du, delta.dv), axis=-1).reshape(-1, 3, 2)
        # In an orthonormal reference basis, J=QR gives (J+tD)R⁻¹.
        R = np.linalg.qr(J, mode="r")
        stretches = np.linalg.svd((J + fractions * D) @ np.linalg.inv(R), compute_uv=False)
        values = stretches.reshape(len(fractions), len(leaves), -1, 2)
        for leaf, xy in zip(leaves, values.swapaxes(0, 1), strict=True):
            assert leaf.stretch_lower <= xy[..., 1].min() + 1e-10
            assert leaf.stretch_upper >= xy[..., 0].max() - 1e-10
            assert leaf.anisotropy_upper >= (xy[..., 0] / xy[..., 1]).max() - 1e-10
        count += stretches.size // 2
    return count


def sample_paths(s, move, report):
    import numpy as np

    for chart, x, y in s.poles[0].sites:
        assert x == y == 1
        width = min(1 - r.bounds.u0 for r in report.regions_at(chart, 1, 1))
        d = np.r_[0.0, np.geomspace(1.0 - np.nextafter(1.0, 0.0), 0.9 * width, 32)]
        u = 1 - np.stack([d, d, d * 0])
        v = 1 - np.stack([d, d * 0, d])
        for t in (0.25, 0.5, 1.0):
            q = move.deformation(chart, u, v, fraction=t, allow_poles=True)
            assert q.min_stretch.min() >= report.stretch_lower
            assert q.max_stretch.max() <= report.stretch_upper
            assert q.anisotropy.max() <= report.anisotropy_upper


def sweep_budget(move, report):
    previous = None
    for cap in (0, report.coefficient_boxes // 2, report.coefficient_boxes):
        check = move.check_motion(**LIMITS, max_coefficient_boxes=cap)
        assert check.coefficient_boxes == cap
        assert check.boxes_checked == report.boxes_checked
        if previous is None:
            unresolved = len(check.issues)
            assert check.status == "unresolved"
        else:
            assert {(r.chart, r.bounds) for r in check.issues} <= {
                (r.chart, r.bounds) for r in previous.issues
            }
            assert check.stretch_lower >= previous.stretch_lower
            assert check.stretch_upper <= previous.stretch_upper
        previous = check
    assert previous == report
    return unresolved


def check_strict(s, move):
    strict = move.check_motion(**{**LIMITS, "allow_poles": False})
    assert strict.status == "unresolved"
    for site in s.poles[0].sites:
        assert strict.issues_at(*site)
        try:
            move.deformation(*site)
        except ValueError:
            continue
        raise AssertionError("exact pole accepted without a limiting frame")


def check_reuse(s, move, report):
    from mesh_surf import MotionIndex

    index = MotionIndex(s)
    assert move.check_motion(motion_index=index, **LIMITS) == report
    assert move.check_motion(motion_index=index, **LIMITS) == report
    assert index.coefficient_hits == report.coefficient_boxes
    opts = {**LIMITS, "max_stretch": 1.00001, "max_probes": 5}
    assert move.check_motion(motion_index=index, **opts) == move.check_motion(**opts)
    half = move.scaled(0.5)
    assert half.check_motion(motion_index=index, **LIMITS) == half.check_motion(**LIMITS)
    assert index.coefficient_hits == 0


def check_collapse(s):
    from mesh_surf import plan_control_moves

    move = plan_control_moves(s, {i: -p for i, p in s.control_points.items()})
    r = move.check_motion(**{**LIMITS, "max_boxes": 4096, "max_probes": 32})
    assert r.status == "violation" and r.witness_region in r.issues
    w = r.witness
    assert w.reason == "area" and abs(w.fraction - 0.5) < 1e-10
    ratio, t = move.fold_sample(*w.site, side=w.side, allow_poles=True)
    assert abs(w.value - ratio) < 1e-12 and abs(w.fraction - t) < 1e-12


def benchmark(repeats=5):
    from statistics import median
    from time import perf_counter

    from mesh_surf import MotionIndex

    print("handles,capacity,median_ms,hits_per_repeat")
    for level in LEVELS:
        s, move, report = case(level)
        for capacity in (0, 256):
            index = MotionIndex(s, coefficient_capacity=capacity)
            assert move.check_motion(**LIMITS, motion_index=index) == report
            times = []
            for _ in range(repeats):
                start = perf_counter()
                other = move.check_motion(**LIMITS, motion_index=index)
                times.append(perf_counter() - start)
                assert other == report
            hits = index.coefficient_hits // repeats
            assert hits == (report.coefficient_boxes if capacity else 0)
            print(f"{level},{capacity},{median(times) * 1000:.3f},{hits}")


def audit():
    samples = 0
    print("handles,interval_only_issues,coefficient_boxes,stretch_lower,stretch_upper")
    for level in LEVELS:
        s, move, r = case(level)
        samples += sample_leaves(s, move, r)
        sample_paths(s, move, r)
        check_strict(s, move)
        unresolved = sweep_budget(move, r)
        check_reuse(s, move, r)
        if level == 1:
            check_collapse(s)
        print(
            f"{level},{unresolved},{r.coefficient_boxes},{r.stretch_lower:.8f},{r.stretch_upper:.8f}"
        )
    print(samples, "independent sample comparisons")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    if args.audit:
        audit()
    if args.benchmark:
        benchmark()
    if not args.audit and not args.benchmark:
        parser.print_help()
