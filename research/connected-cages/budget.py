"""Audit the trade between spline evaluations and retained trim triangles."""

import argparse
from math import pi

from area import cylinder
from creases import whole

from mesh_surf import tessellate_to_properties


def audit():
    trim = whole(cylinder())
    for cap in (682, 1000, 1500, 3500):
        for policy in ("decisive", "adaptive"):
            result = tessellate_to_properties(
                trim,
                chord_tolerance=1.0,
                mass_tolerance=0.01,
                normal_tolerance=0.35,
                bound_normals=True,
                bounded=True,
                max_elements=cap,
                strategy=policy,
            )
            assert sum(h.new_evaluations for h in result.history) == result.elements_checked <= cap
            assert result.converged == (policy == "adaptive")
            if result.converged:
                mesh = result.mesh
                assert mesh.normal_bound <= 0.35 and mesh.error_bound <= result.chord_tolerance
                lo, hi = result.check.errors.mass
                assert lo <= abs(pi / 2 - mesh.facet_area) <= hi <= 0.01
            print(
                cap,
                policy,
                result.elements_checked,
                len(result.mesh.triangles),
                result.passes,
                result.reason or "pass",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    if parser.parse_args().audit:
        audit()
    else:
        parser.print_help()
