"""Compare unconstrained and locally shape-preserving drags at one chart site."""

import argparse

import numpy as np

from mesh_surf import JetConstraint, SiteEditor, SplineMesh, plan_point_move


def audit():
    s = SplineMesh(
        [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0.7)],
        [(0, 1, 2, 3), (1, 4, 2)],
        weights=[1, 0.8, 1.3, 0.75, 1],
        corner_rule="g2",
    )
    ids = s.insert_segment(4, "u", 0.47).created
    site = (4, 0.48, 0.53)
    pin = (4, 0.61, 0.39)
    d = 0.001 * s.normal(*site)

    def constrained(order, pins=()):
        return SiteEditor(s, site, order=order, pins=pins, controls=ids).plan_offset(d)

    plans = [
        plan_point_move(s, site, d, relative=True, controls=ids),
        constrained(1),
        constrained(2),
        constrained(2, [JetConstraint(pin)]),
    ]
    u, v = np.mgrid[0.25:0.75:65j, 0.25:0.75:65j]
    old = s.point(4, u, v)
    for k, p in enumerate(plans):
        turn = p.normal_rotation(*site)
        change = np.max(abs(p.shape_operator(*site) - s.shape_operator(*site)))
        travel = np.linalg.norm(p.frame(4, u, v).point - old, axis=2).max()
        drift = np.linalg.norm(p.offset_at(*pin))
        bound = p.position_bound()
        print(k, *(f"{x:.5g}" for x in (turn, change, drift, p.deviation_bound, travel, bound)))
        np.testing.assert_allclose(p.offset_at(*site), d, atol=1e-13)
        assert travel <= bound and p.residual < 1e-12
        if k >= 1:
            assert turn < 1e-12
        if k >= 2:
            assert change < 1e-10
        if k == 3:
            assert drift < 1e-13


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    if parser.parse_args().audit:
        audit()
    else:
        parser.print_help()
