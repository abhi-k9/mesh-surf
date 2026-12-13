# Point, tangents and oriented unit normal

[Usage](../../README.md#evaluate-a-point-tangents-and-normal-together) · [Panel](../../mesh_surf/panel.py) · [Connected cage](../../mesh_surf/spline_mesh.py) · [Tests](../../tests/test_frames.py) · [Benchmark](frames.py)

## A first-order surface frame

`frame` returns $(S,S_u,S_v,N)$ at one or many native addresses. At a regular site $N$ is the normalized cross product of the two tangents. The normal calculation scales each tangent before the cross product. The returned tangents themselves retain the analytic speed and angle, useful for lengths, area and parameter-space motion. Choose `side` for one-sided derivatives at a knot and the incident chart for a crease.

At a singular cubic corner, the two chart partials vanish. Preserve those zeros in the result before evaluating the same limiting normal used by `normal()`. Its two directions come from the oriented pure second partials. A batch containing an undefined normal raises `ValueError`. A trim checks membership once and rejects stale views.

## Work and accuracy

The [script](frames.py) queries 4,096 sites per surface and times seven alternating calls to `derivatives()` plus `normal()` and to `frame()`. It uses the [weighted panel and edited mixed cage](cell_groups.md). The combined path locates each site once and requests first derivatives. A chart sector containing a singular corner also needs second derivatives. Timings are medians from one run with one OpenBLAS thread.

| Surface | Separate calls | Combined | Maximum absolute change |
| --- | ---: | ---: | ---: |
| Weighted panel | 12.608 ms | 4.993 ms | 0 |
| Edited chart | 25.864 ms | 10.517 ms | 0 |
| Trimmed chart | 26.178 ms | 15.179 ms | 0 |

## Triangle corners

[Request normals on a trim](../../README.md#keep-one-sided-normals-at-creases) · [Implementation](../../mesh_surf/_tessellate.py) · [Regression tests](../../tests/test_corner_normals.py)

A shared vertex can belong to several charts, a crease or the differently oriented faces of a solid. The mesh stores one analytic normal per **triangle corner** alongside its native UV. At a paired rim the common stored position can differ slightly from each source point. Use the position table for connectivity and the original spline parameter for the normal.

For a native parameter component $a$ at the current corner and $b,c$ at the other two, use the minus side when $b-a<a-c$. This is the sign of displacement toward the centroid. Comparing differences avoids rounding the centroid back onto an endpoint of a tiny translated span. An exact tie uses the plus side. Repeat for both axes and evaluate together by chart and side, processing up to 2,048 triangles at a time. The read-only result needs nine binary64 values per triangle.

On the ridge $z=1-2|u-1/2|$, the two unit normals are $(-2,0,1)/\sqrt5$ and $(2,0,1)/\sqrt5$. Both occur on the same shared edge. On a capped quadratic bowl, compare the final oriented normals at every solid corner against the exact gradient of the quadratic or the upward lid normal. The largest vector error in one audit of 1,890 corners was $3.38\times10^{-16}$. Tests also check an inward-facing cavity and an edited mixed cage.

Shell assembly preserves the field when all parts supply it. Reversing a triangle changes both the order and sign of its three normals. Solid classification applies that rule again on a cavity boundary. The arrays on the inputs stay unchanged. Undefined normals fail a requested trim evaluation. A synchronized pair reports `undefined_normal` and withholds both meshes.

## Next step

Move the ridge peak from $u=0.5$ to $u=0.37$, keep the linear sides and set `chord_tolerance=0.01`. The positional bound passes at 0.008379. Yet 69 of 270 triangles cross the knot and the incident normals differ by 127.48°. Interpolating normals across such a triangle cannot reproduce the sharp fold.

Conform triangles to selected C⁰ knot segments. Check segment endpoints, trim holes and synchronized edges before adding any new splits.

## Reproduce

```sh
OPENBLAS_NUM_THREADS=1 python -W error research/connected-cages/frames.py --audit
python -W error -m unittest discover -s tests
```
