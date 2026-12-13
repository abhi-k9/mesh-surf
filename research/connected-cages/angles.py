"""Compare model-space chord and angular criteria."""

import argparse

import numpy as np
from creases import whole

from mesh_surf import SplinePanel


def bowl():
    h = (0.25, -0.25, 0.25)
    return whole(
        SplinePanel(
            [[[u / 2, v / 2, x + y] for v, y in enumerate(h)] for u, x in enumerate(h)], degree=2
        )
    )


def audit():
    v = bowl()
    for tolerance in (0.2, 0.05, 0.01, 0.002):
        m = v.tessellate(chord_tolerance=tolerance, normals=True)
        assert not m.truncated and m.max_error <= tolerance
        x, y = m.uv.transpose(2, 0, 1)
        normal = np.stack((1 - 2 * x, 1 - 2 * y, np.ones_like(x)), axis=-1)
        normal /= np.linalg.norm(normal, axis=2, keepdims=True)
        a, b, c = m.vertices[m.triangles].transpose(1, 0, 2)
        face = np.cross(b - a, c - a)
        face /= np.linalg.norm(face, axis=1, keepdims=True)
        angle = np.arccos(np.clip(np.sum(face[:, None] * normal, axis=2), -1, 1))
        np.testing.assert_allclose(m.corner_angles, angle, atol=1e-12, rtol=0)
        print(
            f"chord {tolerance:.3g}  {len(m.triangles)} triangles  worst corner {np.degrees(m.max_corner_angle):.4f} degrees"
        )

    for degrees in (15, 8, 5, 2):
        m = v.tessellate(chord_tolerance=0.2, normal_tolerance=np.deg2rad(degrees))
        assert not m.truncated and m.max_normal_error <= np.deg2rad(degrees)
        assert m.max_corner_angle <= m.max_normal_error
        print(
            f"target {degrees} degrees  {len(m.triangles)} triangles  measured {np.degrees(m.max_normal_error):.4f} degrees"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", action="store_true")
    if parser.parse_args().audit:
        audit()
    else:
        parser.print_help()
