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

## Next step

Carry one-sided analytic normals to tessellated trim corners. A shared position on a crease or paired trim can have distinct incident normals. Preserve those values even when both faces use the same vertex ID.

## Reproduce

```sh
OPENBLAS_NUM_THREADS=1 python -W error research/connected-cages/frames.py --audit
python -W error -m unittest discover -s tests
```
