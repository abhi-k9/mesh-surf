# Tracing intersections across chart boundaries

[API and example](../../README.md#trace-intersection-curves) · [Marcher](../../mesh_surf/_trace.py) · [Local solve](../../mesh_surf/_continuation.py) · [Chart transitions](../../mesh_surf/_trace_domain.py) · [Tests](../../tests/test_tracing.py) · [Audit](tracing.py)

The [contact search](intersections.md) gives starting sites. A regular intersection has one free direction, so a single starting pair can describe a whole component. Follow it on the original edited surfaces. The [contact precision study](contact_precision.md) explains how the marcher keeps a fixed local frame as the active charts change. No tessellation or persistent refinement tree is needed.

![The section in the xy plane is a closed loop. Four colored arcs are mapped to four separate unit squares. At seam C, the top of chart 4 becomes the right edge of chart 3.](tracing.png)

The open circles on the left mark eight search results. Tracing from one of them covers the loop in 163 chords. The query starts inside chart 2, visits 4, 3 and 5, then finishes in 2. It returns five spans because the start splits the first chart's arc. The diagram joins those two pieces for display. For example, at C the two UV addresses are approximately $(0.37458,1)$ in chart 4 and $(1,0.37458)$ in chart 3. Interpolating those UV pairs would leave the seam. Use each span in its own chart.

## Numerical method

The starting points for the method were Patrikalakis, Maekawa and Cho, *Shape Interrogation for Computer Aided Design and Manufacturing*, [§5.8.2.3 on marching and discovering components](https://web.mit.edu/hyperbook/Patrikalakis-Maekawa-Cho/node109.html) and [§6.4.1 on tangential contact](https://web.mit.edu/hyperbook/Patrikalakis-Maekawa-Cho/node123.html). The first distinction matters in practice. A good local continuation method needs a separate strategy to find a starting site on every component. The default search supplies representative contacts. The [optional isolation step](isolation.md) tests for other components before leaving a region.

### A step in model units

Write $X(u,v)$ and $Y(s,t)$ for the two evaluations, including both preimages in a self query. The position equation is $F=X-Y=0$. Its three rows constrain the four unknowns $q=(u,v,s,t)$. At a transverse intersection of regular sheets, choose the oriented unit tangent

$$
T=\frac{n_X\times n_Y}{\lVert n_X\times n_Y\rVert}.
$$

Pull $T$ back through each pair of analytic partials to obtain $\dot q$, with $X_u\dot u+X_v\dot v=Y_s\dot s+Y_t\dot t=T$. This accounts for different parameter speeds and knot units. Scale the two tangent columns independently before forming each reciprocal basis.

1. Predict $q+h\dot q$ for a distance $h$. Limit the predicted movement to one eighth of each parameter range and respect the optional chord limit.
2. Let $P=(X+Y)/2$ at the preceding sample. Correct the four parameters by Newton iteration on $F=0$ and the plane equation $T\cdot((X+Y)/2-P-hT)=0$. Scale the Jacobian columns by inverse partial lengths. Reduce the step on a stalled solve, backward motion, excessive turn or large UV correction.
3. For a chord from $A$ to $B$, use a second solve in the plane through $(A+B)/2$ perpendicular to the chord. Compare the corrected position with that midpoint. Reject a step above `chord_tolerance`, including the closing step. The next trial length uses the local quadratic dependence of sag on chord length, with a safety factor and growth limited to two.
4. Reduce the internal separation target for small crossing angles because a normal residual can move the recovered intersection by approximately the reciprocal sine of that angle. The returned pair must still meet `tolerance`. Once numerical precision, step limits or the local iteration budget prevent progress, return the partial result with a reason.

Both tolerances are in model units. The distance between paired samples is directly evaluated. The midpoint test estimates the deviation of the intervening arc. It can miss oscillations away from the midpoint. For demanding work compare successive runs with a smaller `max_step` and tighter tolerances. There is no certified uniform bound on the distance to the whole curve.

### Knot lines, tiny edits and seams

At a predicted knot or chart edge, replace the plane equation by a fixed coordinate and solve for the remaining three parameters. Test the corrected displacement for earlier crossings. Snap near-endpoint roundoff only after checking the resulting positions. At a smooth internal knot continue in the same coordinates. At a declared C⁰ knot or a creased mesh edge stop so each side retains its own tangent information.

A narrow control edit can fit entirely between three flat samples. For example, insert six face points at the same location on a planar quad, then raise only the last one by 0.003. The active displacement has radius $0.25/4^5$ in the chart. A long predictor can miss the entire change. The tracer also targets the centers and profile intervals of active edits. The test section now reaches the true peak of 0.000375. These locations are nominal near irregular corners, where details can use transformed coordinates.

At a smooth chart edge, identify the incident chart by topology. If the coordinate along the wound edge is $r$, it becomes $1-r$ in the neighboring chart's winding. Either or both sheets can switch charts. Reevaluate the positions and tangent direction, and compute fresh UV velocities before resuming. The spans retain both addresses. A vertex with ambiguous continuation is a stop, as is a collapsed parameter frame.

### Contact classification and repeated seeds

A quadratic touch can have position error of order $\epsilon$ while the normals still differ by order $\sqrt{\epsilon}$. Improve the seed with bounded least squares before using its crossing direction. If the two unit normals are nearly parallel or antiparallel, compare the [shape operators](g2.md) in one orthonormal tangent frame $E$, compensating for opposite orientations.

$$
D=E^\mathsf{T}\left(S_X-\operatorname{sign}(n_X\cdot n_Y) S_Y\right)E.
$$

| Spectrum of the two-dimensional difference | Reported reason | Interpretation at an exact smooth contact |
| --- | --- | --- |
| Two nonzero eigenvalues of the same sign | `isolated` | The sheets separate to second order in every tangent direction. |
| Opposite signs | `branch` | Two candidate tangent lines satisfy the quadratic contact equation. |
| At least one numerically zero eigenvalue | `tangent` | Higher derivatives or a coincidence test may be needed. |

These are local numerical indications. A shallow crossing, a gap below working precision, a contact on a domain boundary or a one-sided derivative at a knot can change the interpretation. The implementation stops at ambiguous contacts. It does not trace along a tangential line or choose a branch through a junction. The separate [singular intersection search](singular.md) locates such events and reports candidate directions and supported overlap regions. The [intersection graph](graph.md) uses those directions to restart the marcher on each admissible ray and reconnect opposite ends.

To avoid retracing, find nearby chords with a compatible chart pair, including equivalent smooth seam coordinates and swapped self sites. Correct a candidate in the seed's normal plane and check both sets of UV coordinates scaled by partial lengths. The regression suite separates two parallel sections only $2\times10^{-5}$ apart at a chord target of $10^{-4}$. This check remains heuristic, especially for nearly singular sheets and partial traces.

## Measurements

The graph $z=(u-0.33)^2+(v-0.67)^2-R^2$ cuts the plane $z=0$ in a circle. For $R=0.2$, the following errors use the distance of each chord midpoint from the analytic circle. The audit also checks that the total unwrapped angle is one revolution, so extra laps fail the test.

| Requested midpoint error | Chords | Largest measured error |
| ---: | ---: | ---: |
| 0.001 | 36 | 0.0008152 |
| 0.0001 | 111 | 0.0000810 |
| 0.00001 | 350 | 0.00000810 |

In 75 sections spanning radii $10^{-5}$ to 0.29, the largest ratio of measured error to target was 0.9702. All 200 randomly oriented plane pairs terminated on domain boundaries. All 24 weighted cube sections closed across the cubic, regular and G² corner rules.

The [single-cell self-crossing](intersections.md) yielded one open arc from 28 seeds, with distinct parameter lines at $u=1/4$ and $u=3/4$. The largest separation of paired sites was $6.36\times10^{-17}$ there and $8.33\times10^{-14}$ on the G² section pictured above. On Python 3.12 and NumPy 2.3.5 with one OpenBLAS thread, representative warm medians over five queries including discovery were about 0.25 s and 0.52 s respectively. These are small CPU examples. Correcting both a trial endpoint and a midpoint requires multiple scalar evaluations on both sheets.

## Discovering additional components

The [component study](isolation.md) extends discovery to multiple interior loops and arcs that leave and reenter a domain. Use `isolate=True` during automatic tracing to request that search. Unresolved regions can remain even when the known curves close.

## Reproduce

Run from the repository root after installing the package. Only the figure requires Matplotlib.

```sh
OPENBLAS_NUM_THREADS=1 python -W error -m unittest discover -s tests
OPENBLAS_NUM_THREADS=1 python -W error research/connected-cages/tracing.py --audit
OPENBLAS_NUM_THREADS=1 python research/connected-cages/tracing.py --figure research/connected-cages/tracing.png
```
