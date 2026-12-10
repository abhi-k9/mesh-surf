"""Reproduce the flat-basis experiments in the accompanying research note."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from math import comb
from statistics import median
from time import perf_counter

import numpy as np
from lrspline import LRSplineSurface


def segment(surface, axis, value, lo, hi, multiplicity=1):
    surface.insert(direction=axis, value=value, start=lo, end=hi, multiplicity=multiplicity)
    surface.generate_ids()


def occupancy(surface):
    return dict(sorted(Counter(len(list(cell.support())) for cell in surface.elements).items()))


def panel():
    surface = LRSplineSurface(11, 11, 4, 4)
    xy = surface.controlpoints
    x, y = xy.T
    surface.controlpoints = np.column_stack((xy, 0.3 * np.sin(3*x) + 0.1*x*y))
    return surface


def angle(left, right):
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(left, right)), left @ right))


def surface_normal(surface, u, v):
    cross = np.cross(surface.derivative(u, v, d=(1, 0)), surface.derivative(u, v, d=(0, 1)))
    return cross / np.linalg.norm(cross)


def knot_key(basis):
    return tuple(basis[0]), tuple(basis[1])


def removal_check(coarse, fine, u, v):
    # Apply insertion to coordinate unit vectors to obtain its coefficient
    # transfer matrix. Dense assembly here makes the small reference transparent.
    operator = coarse.clone()
    order = [knot_key(b) for b in operator.basis]
    operator.controlpoints = np.eye(len(operator))
    segment(operator, 0, 0.5, 0.25, 0.75, 3)
    fine_cp = {knot_key(b): b.controlpoint for b in fine.basis}
    rhs = np.array([fine_cp[knot_key(b)] for b in operator.basis])
    transfer = operator.controlpoints
    # Fix every coarse handle outside the rows changed by knot insertion.
    affected_rows = np.count_nonzero(transfer, axis=1) > 1
    free = np.any(transfer[affected_rows] != 0, axis=0)
    coarse_cp = {knot_key(b): b.controlpoint for b in coarse.basis}
    fit = np.array([coarse_cp[k] for k in order])
    residual = rhs - transfer @ fit
    fit[free] += np.linalg.lstsq(transfer[:,free], residual, rcond=None)[0]
    coeff_error = np.max(np.linalg.norm(transfer @ fit - rhs, axis=1))
    fitted = coarse.clone()
    fitted_by_key = dict(zip(order, fit))
    fitted.controlpoints = np.array([fitted_by_key[knot_key(b)] for b in fitted.basis])
    observed = np.max(np.linalg.norm(fitted(u,v) - fine(u,v), axis=-1))
    assert observed <= coeff_error + 1e-13
    return coeff_error, observed


def panel_edits():
    s = panel()
    uv = np.linspace(0.005, 0.995, 81)
    u, v = np.meshgrid(uv, uv)
    original = s(u, v)
    for m in (2, 3):
        if m == 3:
            smoother = s.clone()
        segment(s, 0, 0.5, 0.25, 0.75, m)
        change = np.max(np.linalg.norm(s(u, v) - original, axis=-1))
        print(f"C{3-m} segment: {len(s)} controls, insertion error {change:.3g}")
        assert change < 1e-13
    exact, sample_err = removal_check(smoother, s, u, v)
    print("C0 to C1 before editing, coefficient and sampled errors:", exact, sample_err)
    assert exact < 1e-13
    # One right-side basis with a nonzero cross-edge derivative.
    index = next(i for i, b in enumerate(s.basis) if np.all(b[0][:3] == 0.5)
                 and b[0][3] > 0.5 and b[1][0] >= 0.25 and b[1][-1] <= 0.75)
    cp = s.controlpoints
    cp[index, 2] += 0.03
    s.controlpoints = cp
    bound, sample_err = removal_check(smoother, s, u, v)
    print("C0 to C1 after editing, coefficient bound and sampled deviation:", bound, sample_err)
    assert bound > 1e-5 and sample_err > 1e-5
    displacement = s(u, v)[..., 2] - original[..., 2]
    outside = (v < 0.25) | (v > 0.75) | (u < 0.5) | (u > 0.75)
    assert np.max(np.abs(displacement[outside])) < 1e-13
    angles = [angle(surface_normal(s, 0.5-1e-9, y), surface_normal(s, 0.5+1e-9, y))
              for y in (0.15, 0.5, 0.85)]
    assert angles[1] > 20 and max(angles[0], angles[-1]) < 1e-5
    print("normal angle across segment (below, middle, above), degrees:", angles)
    return uv, displacement


def cylinder():
    # A rational quadratic quarter circle in homogeneous coordinates, elevated to cubic.
    w = np.sqrt(0.5)
    a, b, c = np.array([[1, 0, 0, 1], [w, w, 0, w], [0, 1, 0, 1]])
    arc = np.array([a, (a+2*b)/3, (2*b+c)/3, c])
    s = LRSplineSurface(4, 4, 4, 4)
    u, v = s.controlpoints.T
    h = arc[np.rint(3*u).astype(int)].copy()
    h[:, 2] = v * h[:, 3]
    s.controlpoints = h
    for axis in (0, 1):
        s.insert_knot(np.arange(1, 8)/8, direction=axis)
    return s


def bernstein(x, degree):
    return np.column_stack([comb(degree, i) * x**i * (1-x)**(degree-i)
                            for i in range(degree+1)])


class Cell:
    def __init__(self, element):
        self.start = np.array(element.start())
        self.span = np.array(element.end()) - self.start
        extraction = element.bezier_extraction()
        controls = np.array([b.controlpoint for b in element.support()])
        assert extraction.min() >= -1e-14
        np.testing.assert_allclose(extraction.sum(axis=0), 1.0, atol=1e-14, rtol=0)
        net = (extraction.T @ controls).reshape(4, 4, 4)  # v, u, homogeneous coordinate
        assert net[..., 3].min() > 0
        self.hull = net[..., :3] / net[..., 3:]
        du = 3 * np.diff(net, axis=1) / self.span[0]
        dv = 3 * np.diff(net, axis=0) / self.span[1]
        self.nets = [net, du, dv, 2*np.diff(du, axis=1)/self.span[0],
                     3*np.diff(du, axis=0)/self.span[1], 2*np.diff(dv, axis=0)/self.span[1]]

    def derivatives(self, uv):
        u, v = ((uv - self.start)/self.span).T
        bu = {p: bernstein(u, p) for p in (1, 2, 3)}
        bv = {p: bernstein(v, p) for p in (1, 2, 3)}
        hs = [np.einsum('ni,nj,jic->nc', bu[net.shape[1]-1], bv[net.shape[0]-1], net)
              for net in self.nets]
        return dehomogenize(hs)


def dehomogenize(hs):
    h, hu, hv, huu, huv, hvv = hs
    w = h[:, 3:]
    p = h[:, :3] / w
    du = (hu[:, :3] - hu[:, 3:]*p) / w
    dv = (hv[:, :3] - hv[:, 3:]*p) / w
    duu = (huu[:, :3] - huu[:, 3:]*p - 2*hu[:, 3:]*du) / w
    duv = (huv[:, :3] - huv[:, 3:]*p - hu[:, 3:]*dv - hv[:, 3:]*du) / w
    dvv = (hvv[:, :3] - hvv[:, 3:]*p - 2*hv[:, 3:]*dv) / w
    return np.array([p, du, dv, duu, duv, dvv])


def query(surface, cells, uv):
    groups = defaultdict(list)
    for i, (u, v) in enumerate(uv):
        groups[surface.element_at(u, v).id].append(i)
    result = np.empty((6, len(uv), 3))
    for key, ids in groups.items():
        result[:, ids] = cells[key].derivatives(uv[ids])
    return result


def timed(function):
    function()
    times = []
    for _ in range(7):
        start = perf_counter()
        function()
        times.append(perf_counter()-start)
    return median(times)*1000


def cylinder_checks():
    s = cylinder()
    for axis in (0, 1):
        segment(s, axis, 0.5625, 0.25, 0.75)
        print("simple split:", len(s), "controls, supports per cell:", occupancy(s))
    crossed = s.clone()
    # One repair for the two simple crossings. Only the horizontal line is extended.
    segment(crossed, 1, 0.5625, 0.125, 1.0)
    print("extended crossing:", len(crossed), "controls, supports per cell:", occupancy(crossed))
    assert set(occupancy(crossed)) == {16}
    for m in (2, 3):
        segment(s, 0, 0.5, 0.25, 0.75, m)
        print(f"crossing + C{3-m}:", len(s), "controls, supports per cell:", occupancy(s))

    cells = {e.id: Cell(e) for e in s.elements}
    rng = np.random.default_rng(412)
    # Exercise every cell including those touching T-junctions. Stay in cell interiors.
    uv = np.vstack([cell.start + rng.uniform(0.001, 0.999, (12, 2))*cell.span
                    for cell in cells.values()])
    fields = query(s, cells, uv)
    u, v = uv.T
    hs = [s(u, v)] + [s.derivative(u, v, d=d) for d in [(1,0),(0,1),(2,0),(1,1),(0,2)]]
    errors = np.max(np.linalg.norm(fields-dehomogenize(hs), axis=-1), axis=1)
    p, du, dv, duu, duv, dvv = fields
    normal = np.cross(du, dv)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    radial = np.column_stack((p[:, :2], np.zeros(len(p))))
    radius_error = np.max(np.abs(np.linalg.norm(radial, axis=1)-1))
    normal_error = np.max(np.linalg.norm(normal-radial, axis=1))
    assert radius_error < 1e-13 and normal_error < 1e-12
    assert np.max(errors) < 1e-10
    np.testing.assert_allclose(dv, np.broadcast_to([0,0,1], dv.shape), atol=2e-13)
    assert np.max(abs(duv)) < 1e-10 and np.max(abs(dvv)) < 1e-10
    np.testing.assert_allclose(np.sum(radial*duu+du*du, axis=1), 0, atol=1e-10)
    # Plane x = 0.8 intersects the exact cylinder on the generator y = 0.6.
    hits = [key for key, cell in cells.items()
            if cell.hull[..., 0].min()-1e-13 <= 0.8 <= cell.hull[..., 0].max()+1e-13]
    print("cylinder:", len(uv), "samples; errors [P, du, dv, duu, duv, dvv]:", errors)
    print("radius, unit normal errors:", radius_error, normal_error)
    print("plane x=0.8 hull candidates:", len(hits), "of", len(cells))
    # Independent inverse parameter of the standard rational quarter-circle arc.
    angle = np.arccos(0.8)
    param = np.sin(angle/2) / (np.sin(angle/2) + np.sin(np.pi/4-angle/2))
    for v in np.linspace(.001,.999,257):
        assert s.element_at(param,v).id in hits
    batch = rng.uniform(0, 1, (10000, 2))
    cell = s.element_at(0.53, 0.53)
    local = cells[cell.id]
    print("ms, 10k positions and all first/second partials:")
    print("  known cell", timed(lambda: local.derivatives(local.start+batch*local.span)))
    print("  distributed, including lookup and grouping", timed(lambda: query(s, cells, batch)))
    return crossed


def plot(uv, displacement, repaired, filename):
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Rectangle
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    crossing = panel()
    for axis in (0, 1):
        segment(crossing, axis, 0.5625, 0.25, 0.75)
    for ax, mesh, title in zip(axes[:2], [crossing, repaired], ["Crossing local splits", "One extension restores 16"]):
        for cell in mesh.elements:
            x, y = cell.start()
            dx, dy = np.array(cell.end())-cell.start()
            color = "#f7ae75" if len(list(cell.support())) > 16 else "#f0f5f5"
            ax.add_patch(Rectangle((x,y), dx, dy, facecolor=color, edgecolor="none"))
        lines = [[(m.span(0)[0], m.span(1)[0]), (m.span(0)[1], m.span(1)[1])] for m in mesh.meshlines]
        ax.add_collection(LineCollection(lines, colors="#758e91", linewidths=0.8))
        ax.plot([.5625,.5625], [.25,.75], color="#08685c", lw=2.5)
        limits = [.25,.75] if mesh is crossing else [.125,1]
        ax.plot(limits, [.5625,.5625], color="#08685c", lw=2.5)
        ax.set_title(title)
    ax=axes[2]
    h=ax.pcolormesh(uv, uv, displacement, cmap="BuPu", shading="nearest", vmin=0)
    ax.plot([.5,.5],[.25,.75],color="#df6b27",lw=2.5)
    ax.set_title("Displacement from one handle")
    fig.colorbar(h, ax=ax, shrink=.7, label="Height change")
    for ax in axes:
        ax.set(xlim=(0,1), ylim=(0,1), aspect="equal", xlabel="u", ylabel="v")
    fig.savefig(filename, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--figure", help="also render the research figure (requires Matplotlib)")
    args = parser.parse_args()
    uv, displacement = panel_edits()
    repaired = cylinder_checks()
    if args.figure:
        plot(uv, displacement, repaired, args.figure)
