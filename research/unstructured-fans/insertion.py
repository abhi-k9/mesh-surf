"""Test nestedness at a quad fan and repeated positive local enrichment.

All arrays act on control coefficients. Checks hold for every coordinate and weight.
"""

import argparse
from itertools import pairwise, product

import numpy as np
from probe import SPLIT, extraction


def restrict(net, u, v):
    return np.einsum("ai,bj,ijc->abc", u, v, net)


def stack(cells):
    return np.vstack([net.reshape(-1, net.shape[-1]) for net in cells.values()])


def reapply(n):
    """Can an unconstrained new control cage reproduce all old inner cells?"""
    _, cells = extraction(n)
    refined = stack(cells)
    target = stack({(i, u, v): restrict(cells[i, 0, 0], SPLIT[u], SPLIT[v]) for i, u, v in cells})
    transfer, _, rank, _ = np.linalg.lstsq(refined, target, rcond=None)
    assert rank == refined.shape[1]
    error = np.linalg.norm(refined @ transfer - target) / np.linalg.norm(target)
    if n == 4:
        assert error < 1e-13
    else:
        assert error > 1e-3
    print(f"valence {n}, reapplying the mask, relative residual {error:.6g}")


QUARTERS = tuple(inner @ outer for outer in SPLIT for inner in SPLIT)
# A plateau followed by the descending integral of a quadratic cardinal
# B-spline. The first and second derivatives vanish at both ends.
PROFILE = np.array([[1, 1, 1, 1], [1, 1, 1, 5 / 6], [5 / 6, 2 / 3, 1 / 3, 1 / 6], [1 / 6, 0, 0, 0]])


def check_seams(n, cells, outer, boundary_order):
    """Compare the full Bernstein traces and derivatives, including the old boundary."""

    def match(a, b, order, ratio=1):
        for d in range(order + 1):
            np.testing.assert_allclose(
                np.diff(a, n=d, axis=0)[-1] * ratio**d,
                np.diff(b, n=d, axis=0)[0],
                atol=3e-14,
                rtol=0,
            )

    for i, j in product(range(n), range(4)):
        for k in (0, 1, 2):
            match(cells[i, k, j], cells[i, k + 1, j], 2)
            match(cells[i, j, k].swapaxes(0, 1), cells[i, j, k + 1].swapaxes(0, 1), 2)
        # The inward axes on the two sides of a spoke are oppositely oriented.
        match(cells[(i - 1) % n, 0, j][::-1], cells[i, j, 0].swapaxes(0, 1), 1)
        match(cells[i, 3, j], restrict(outer[i, 1, 0], np.eye(4), QUARTERS[j]), boundary_order, 4)
        match(
            cells[i, j, 3].swapaxes(0, 1),
            restrict(outer[i, 0, 1], QUARTERS[j], np.eye(4)).swapaxes(0, 1),
            boundary_order,
            4,
        )


def insert(n, count=6):
    labels, current = extraction(n)
    outside = []
    worst, peak = 0.0, 0
    for step in range(count):
        inside, phi = {}, {}
        for i, u, v in product(range(n), range(4), range(4)):
            inside[i, u, v] = restrict(current[i, 0, 0], QUARTERS[u], QUARTERS[v])
            phi[i, u, v] = np.outer(PROFILE[u], PROFILE[v])[..., None]

        a = stack(inside)
        if step == 0:
            # Leave a margin when taking a share of each Bernstein column.
            h = stack(phi)
            active = h[:, 0] > 0
            donated = 0.8 * np.min(a[active] / h[active], axis=0)
            gain = donated.sum()
            assert gain > 0
            weights = donated / gain
            new = {
                k: np.concatenate((net - phi[k] * donated, gain * phi[k]), axis=-1)
                for k, net in inside.items()
            }
        else:
            # Of the added handles only the most recent one reaches this plateau.
            # Splitting its constant coefficient leaves a compact annular function.
            np.testing.assert_allclose(a[:, -1], gain, atol=1e-15, rtol=0)
            weights = np.zeros(a.shape[1])
            weights[-1] = 1
            new = {
                k: np.concatenate((net[..., :-1], gain * (1 - phi[k]), gain * phi[k]), axis=-1)
                for k, net in inside.items()
            }

        outer = {
            k: np.pad(net, ((0, 0), (0, 0), (0, 1)))
            for k, net in current.items()
            if k[1:] != (0, 0)
        }
        check_seams(n, new, outer, 1 if step == 0 else 2)
        outside = [np.pad(net, ((0, 0), (0, 1))) for net in outside]
        outside.append(stack(outer))
        transfer = np.vstack((np.eye(len(weights)), weights))
        residual = np.max(abs(stack(new) @ transfer - a))
        worst = max(worst, residual)
        assert residual < 2e-15
        flat = np.vstack([*outside, stack(new)])
        assert np.min(flat) >= 0
        np.testing.assert_allclose(flat.sum(axis=1), 1, atol=3e-15, rtol=0)
        assert np.linalg.matrix_rank(flat) == len(labels) + step + 1
        active_per_cell = (
            (flat[:, len(labels) :].reshape(-1, 16, step + 1) > 0).any(axis=1).sum(axis=1)
        )
        peak = max(peak, active_per_cell.max())
        assert peak <= 2
        current = new

    print(
        f"valence {n}, {len(labels)} -> {flat.shape[1]} independent controls, "
        f"{peak} active additions at most, influence {gain:.6g}, max transfer error {worst:.3g}"
    )


def figure(path):
    """Show the profile in the parameter chart, scaled by its central value."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    def profile(t):
        span = np.minimum(t * 4, 4)
        i = np.minimum(span.astype(int), 3)
        s = span - i
        a, b, c, d = PROFILE[i].T
        return a * (1 - s) ** 3 + 3 * b * s * (1 - s) ** 2 + 3 * c * s * s * (1 - s) + d * s**3

    fig, (fan, plot) = plt.subplots(
        1, 2, figsize=(11, 4.3), width_ratios=(1, 1.7), layout="constrained"
    )
    cmap = LinearSegmentedColormap.from_list("influence", ["#eef2f6", "#73cfc6", "#005d6e"])
    t = np.linspace(0, 1, 141)
    u, v = np.meshgrid(t, t)
    first = np.outer(profile(t), profile(t)) - np.outer(profile(4 * t), profile(4 * t))
    angles = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, 6)
    spokes = np.column_stack((np.cos(angles), np.sin(angles)))
    for a, b in pairwise(spokes):
        x, y = u * a[0] + v * b[0], u * a[1] + v * b[1]
        fan.pcolormesh(x, y, first, cmap=cmap, shading="gouraud")
        fan.plot(
            [0, a[0], a[0] + b[0], b[0]], [0, a[1], a[1] + b[1], b[1]], color="#516879", lw=0.8
        )
    fan.set_aspect("equal")
    fan.axis("off")
    fan.set_title("First handle after a second insertion", loc="left", weight="bold", fontsize=11)
    radius = np.linspace(0, 6.6, 700)
    histories = [profile(4 ** (i - radius)) for i in range(6)] + [np.zeros_like(radius)]
    colors = ["#005d6e", "#e26b31", "#5368af", "#b14a6e", "#359573", "#795994"]
    for i, color in enumerate(colors):
        y = histories[i] - histories[i + 1]
        plot.plot(radius, y, lw=2.4, color=color)
        plot.fill_between(radius, y, color=color, alpha=0.09)
        plot.text(i + 1, 1.04, str(i + 1), ha="center", weight="bold", color=color)
    plot.set(
        xlim=(0, 6.6),
        ylim=(0, 1.15),
        yticks=[0, 0.25, 0.5, 0.75, 1],
        ylabel="Added basis weight / central gain",
        xlabel="Distance along a spoke, moving toward the vertex",
    )
    plot.set_xticks(np.arange(7), ["1"] + [f"1/{4**i}" for i in range(1, 7)])
    plot.set_title(
        "Six insertions, at most two active additions", loc="left", fontsize=11, weight="bold"
    )
    plot.spines[["top", "right"]].set_visible(False)
    plot.tick_params(colors="#516879", labelsize=9)
    plot.grid(axis="y", alpha=0.2)
    fig.savefig(path, dpi=155)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", help="optional output filename, requires Matplotlib")
    args = parser.parse_args()
    for valence in (3, 4, 5):
        reapply(valence)
    for valence in (3, 5, 6, 8):
        insert(valence)
    if args.figure:
        figure(args.figure)
