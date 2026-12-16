"""Independent analytical checks of continuous spline separation and closest approach."""

import argparse
from itertools import pairwise

import numpy as np

from mesh_surf import SplinePanel, plan_control_moves


def rectangle(offset, delta, scale):
    s = SplinePanel(
        [[(np.array([x, y, 0]) + offset) * scale for y in (0, 1)] for x in (0, 1)], degree=1
    )
    return plan_control_moves(s, {i: scale * delta for i in s.control_points}, relative=True)


def exact(offset, velocity):
    """Distance between translating unit squares, minimized in piecewise quadratics."""
    widths = np.array([1.0, 1.0, 0.0])
    cuts = {0.0, 1.0}
    for x, d, w in zip(offset, velocity, widths):
        if d:
            cuts.update(t for t in ((w - x) / d, (-w - x) / d) if 0 < t < 1)
    candidates = set(cuts)
    knots = sorted(cuts)
    for left, right in pairwise(knots):
        center = offset + velocity * (0.5 * (left + right))
        active = abs(center) > widths
        speed = velocity * active
        if np.any(speed):
            start = offset - np.sign(center) * widths
            candidates.add(np.clip(-(start @ speed) / (speed @ speed), left, right))
    return min(
        (np.linalg.norm(np.maximum(abs(offset + velocity * t) - widths, 0)), t) for t in candidates
    )


def audit_rectangles():
    rng = np.random.default_rng(1138)
    total = converged = clear = hits = eligible = 0
    largest = 0.0
    for scale in [1e-7, 1.0, 1e7]:
        for _ in range(20):
            offset = rng.uniform(-2, 2, 3)
            speed = rng.uniform(-3, 3, 3)
            travel = rng.uniform(-3, 3, 3)
            a = rectangle(np.zeros(3), travel, scale)
            b = rectangle(offset, travel + speed, scale)
            distance, t = exact(offset, speed)
            result = a.clearance(b, max_gap=1e-9 * scale)
            assert (
                result.lower / scale <= distance + 2e-12
                and result.upper / scale >= distance - 2e-12
            )
            largest = max(largest, result.gap / scale)
            converged += int(result.converged)
            reach = a.check_pair(b, tolerance=(distance + 0.001) * scale, max_probes=1)
            assert not reach.clear and reach.first_possible <= t + 1e-10
            hits += int(bool(reach.witnesses))
            if distance > 0.001:
                eligible += 1
                miss = a.check_pair(b, tolerance=(distance - 0.001) * scale, max_probes=1)
                assert not miss.witnesses
                clear += int(miss.clear)
            total += 1
    assert total == hits == converged == 60 and clear == eligible == 57
    print(
        "rectangle pairs",
        total,
        "converged",
        converged,
        "measured",
        hits,
        "misses excluded",
        clear,
        "of",
        eligible,
        "largest normalized bracket",
        largest,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    if parser.parse_args().audit:
        audit_rectangles()
    else:
        parser.print_help()
