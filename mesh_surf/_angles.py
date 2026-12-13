"""Angular agreement between stored triangles and analytic surface normals."""

import numpy as np

from ._patch import normal_field


def facet_directions(xyz):
    """Scaled unit directions and a mask for usable triangles."""
    a, b, c = xyz.transpose(1, 0, 2)
    with np.errstate(over="ignore"):
        return normal_field(b - a, c - a)


def normal_angles(xyz, normals):
    """Unsigned angles in radians. Undefined triangle directions give infinity."""
    face, regular = facet_directions(xyz)
    face = face[:, None, :]
    sine = np.hypot.reduce(np.cross(face, normals), axis=-1)
    cosine = np.sum(face * normals, axis=-1)
    return np.where(regular[:, None], np.arctan2(sine, cosine), np.inf)


class CornerAngles:
    """Read-only angle diagnostics for snapshots with per-corner normals."""

    @property
    def corner_angles(self):
        """Angles (T,3) to oriented facet normals in radians, or None without normals."""
        if self.corner_normals is None:
            return None
        result = np.empty(self.triangles.shape)
        for i in range(0, len(result), 4096):
            group = slice(i, i + 4096)
            result[group] = normal_angles(
                self.vertices[self.triangles[group]], self.corner_normals[group]
            )
        result.setflags(write=False)
        return result

    @property
    def max_corner_angle(self):
        """Largest corner angle in radians. A collapsed facet gives infinity."""
        angles = self.corner_angles
        return None if angles is None else float(angles.max())
