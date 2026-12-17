"""Test and time repeated translations of selected rational controls."""

import argparse

import numpy as np
from drags import panel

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


def audit():
    regions()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    if args.audit:
        audit()
