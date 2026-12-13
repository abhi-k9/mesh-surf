"""Batched constrained Newton steps for closest points in UV triangles."""

import numpy as np

_EPS = np.finfo(float).eps


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def length(v):
    return np.hypot.reduce(v, axis=-1)


def contains(triangles, uv):
    """Half-plane tests in the original counterclockwise triangles."""
    sides = triangles[:, [1, 2, 0]] - triangles
    p = uv[:, None] - triangles
    return (sides[:, :, 0] * p[:, :, 1] >= sides[:, :, 1] * p[:, :, 0]).all(axis=1)


def _quadratic(tri, g, h):
    """Minimize a convex quadratic over a triangle in displacement space.

    Try the unconstrained stationary point. Otherwise compare the exact
    minima of the three univariate models, including both endpoints.
    """
    a, b, c = h[:, 0, 0], h[:, 0, 1], h[:, 1, 1]
    det = a * c - b * b
    regular = det > 32 * _EPS * a * c
    u, v = g.T
    step = np.column_stack((b * v - c * u, b * u - a * v)) / np.where(regular, det, 1.0)[:, None]
    outside = ~regular | ~contains(tri, step)
    if outside.any():
        start = tri[outside]
        edge = start[:, [1, 2, 0]] - start
        h, g = h[outside], g[outside, None]
        linear = _dot(edge, g + start @ h)
        curvature = _dot(edge, edge @ h)
        t = np.clip(-linear / np.where(curvature > 0, curvature, 1.0), 0.0, 1.0)
        t = np.where(curvature > 0, t, linear < 0)
        trial = start + t[:, :, None] * edge
        cost = _dot(trial, g + 0.5 * (trial @ h))
        step[outside] = trial[np.arange(len(trial)), cost.argmin(axis=1)]
    return step


def _model(derivatives, points, span, tri):
    """Scale each native axis by its cell width before forming the Hessian."""
    p, du, dv, duu, duv, dvv = derivatives
    r = p - points
    jac = np.stack((du, dv), axis=1) * span[:, :, None]
    # Normalize before forming products of first and second derivatives.
    # This keeps the 2x2 determinants useful on very large or small solids.
    scale = np.maximum(abs(jac).max(axis=(1, 2)), abs(r).max(axis=1))
    scale = np.where(scale > 0, scale, 1.0)
    jac = jac / scale[:, None, None]
    r = r / scale[:, None]
    metric = jac @ jac.transpose(0, 2, 1)
    gradient = _dot(jac, r[:, None])
    # The constrained linearized correction is a model-space residual. It
    # vanishes at a boundary optimum even with a nonzero normal gradient.
    linear = _quadratic(tri, gradient, metric)
    residual = length(np.einsum("ij,ijk->ik", linear, jac)) * scale
    second = np.column_stack([_dot(r, d) for d in (duu, duv, duv, dvv)]).reshape(-1, 2, 2)
    hessian = metric + second * span[:, None] * span[:, :, None] / scale[:, None, None]
    a, b, c = hessian[:, 0, 0], hessian[:, 0, 1], hessian[:, 1, 1]
    convex = (a > 0) & (c > 0) & (a * c - b * b > 32 * _EPS * a * c)
    step = linear.copy()
    if convex.any():
        step[convex] = _quadratic(tri[convex], gradient[convex], hessian[convex])
    # A collapsed tangent frame can give a spurious stationary point.
    u, v = metric[:, 0, 0], metric[:, 1, 1]
    singular = u * v - metric[:, 0, 1] ** 2 <= 32 * _EPS * u * v
    return step * span, residual, singular


def _advance(domain, uv, step, low, high, points, old):
    """Backtrack on a feasible segment. Allow for noise in the evaluated XYZ."""
    new = uv.copy()
    moving = np.arange(len(uv))
    for _ in range(16):
        candidate = np.clip(uv[moving] + step[moving], low[moving], high[moving])
        xyz = domain.point(candidate)
        d = length(xyz - points[moving])
        slack = 16 * _EPS * np.maximum(abs(xyz).max(axis=1), old[moving])
        accept = d <= old[moving] + slack
        new[moving[accept]] = candidate[accept]
        moving = moving[~accept]
        if not len(moving):
            break
        step[moving] *= 0.5
    return new


def solve(domain, rows, points, uv, tolerance, limit):
    """One start per point/triangle pair. Retire converged and stalled rows."""
    xyz = np.empty_like(points)
    residual = np.empty(len(rows))
    iterations = np.zeros(len(rows), dtype=np.intp)
    active = np.arange(len(rows))
    for i in range(limit + 1):
        k = rows[active]
        x = uv[active]
        low, high = domain.low[k], domain.high[k]
        span = high - low
        jet = domain.derivatives(k, x)
        xyz[active] = jet[0]
        tri = (domain.triangles[k] - x[:, None]) / span[:, None]
        step, error, singular = _model(jet, points[active], span, tri)
        distance = length(jet[0] - points[active])
        error[singular] = np.where(distance[singular] <= tolerance, distance[singular], np.inf)
        residual[active] = error
        iterations[active] = i
        advance = error > tolerance
        if i == limit or not advance.any():
            break
        active = active[advance]
        trial = _advance(
            domain,
            x[advance],
            step[advance],
            low[advance],
            high[advance],
            points[active],
            distance[advance],
        )
        moved = (trial != uv[active]).any(axis=1)
        uv[active] = trial
        active = active[moved]
        if not len(active):
            break
    return xyz, residual, iterations
