"""Figure 'optimal_carousel': (a) the heading uncertainty principle <|U|^2> <psi_dot^2> >= 1 (Theorem 1): random
balanced headings lie above the hyperbola, uniform rotation on it; (b) the price floor: RMS heading deviation against
the mean resultant (DC leakage) of the heading, with the infeasible region below the exact frontier (convex hull of
(cos x, x^2)); (c) residual drift after the reacquisition update relative to holding the course in the exact model at
the simulator's parameters, with the vehicle's own tracker generating the headings (results/exp17_theory.json).
Writes figures/optimal_carousel.{pdf,png}."""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from scipy.special import jv

ROOT = os.path.join(os.path.dirname(__file__), "..")


def U_stats(ps_, P, n=6000):
    t = np.linspace(0, P, n, endpoint=False)
    h = P / n
    u = np.exp(1j * ps_)
    c0 = u.mean()
    U = np.cumsum(u - c0) * h
    U -= U.mean()
    pd = np.gradient(ps_, h)
    return abs(c0), float(np.mean(np.abs(U) ** 2)), float(np.mean(pd ** 2))


def random_balanced(n_try=500, seed=3):
    rng = np.random.default_rng(seed)
    tt = np.linspace(0, 2 * np.pi, 3000, endpoint=False)
    pts = []
    for k in range(n_try):
        m = rng.integers(2, 8)
        a, b = rng.normal(size=m) / np.arange(1, m + 1), rng.normal(size=m) / np.arange(1, m + 1)
        drift = rng.integers(-2, 3)
        T = rng.uniform(0.5, 4.0)                          # random period, so the scatter spans both axes
        f = lambda s: drift * tt + s * sum(a[j] * np.cos((j + 1) * tt) + b[j] * np.sin((j + 1) * tt) for j in range(m))
        ss = np.linspace(0.05, 8, 240)
        mr = [abs(np.mean(np.exp(1j * f(s)))) for s in ss]
        j = int(np.argmin(mr))
        if mr[j] > 0.01:
            continue
        c0, U2, pd2 = U_stats(f(ss[j]), 2 * np.pi, n=len(tt))
        # rescale time by T/(2 pi): U2 scales as T^2, psidot^2 as T^-2
        s = T / (2 * np.pi)
        pts.append((pd2 / s ** 2, U2 * s ** 2))
    return np.array(pts)


def frontier(n=4000):
    """Lower boundary of {(E cos x, E x^2)} over heading distributions on [-pi, pi]: lower convex hull of (cos x, x^2)."""
    x = np.linspace(0, np.pi, n)
    P = np.c_[np.cos(x), x ** 2]
    P = P[np.argsort(P[:, 0])]
    hull = []
    for p in P:
        while len(hull) >= 2 and ((hull[-1][0] - hull[-2][0]) * (p[1] - hull[-2][1]) - (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-2][0])) <= 0:
            hull.pop()
        hull.append(p)
    H = np.array(hull)
    return H[:, 0], np.degrees(np.sqrt(H[:, 1]))


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from probe import plotstyle as ps
    th = json.load(open(os.path.join(ROOT, "results", "exp17_theory.json")))
    ps.setup()
    C = dict(spin=ps.PALETTE[6], recip=ps.PALETTE[3], dither=ps.PALETTE[2], sinus=ps.PALETTE[1], rand=ps.INK3, hold=ps.PALETTE[0])
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55))
    fig.subplots_adjust(left=0.075, right=0.99, top=0.9, bottom=0.31, wspace=0.38)

    # (a) uncertainty principle
    ax = axes[0]
    pts = random_balanced()
    ax.scatter(pts[:, 0], pts[:, 1], s=4, color=C["rand"], alpha=0.55, lw=0)
    xx = np.logspace(np.log10(pts[:, 0].min() * 0.5), np.log10(pts[:, 0].max() * 2), 50)
    ax.plot(xx, 1 / xx, color=ps.INK, lw=1.2)
    r = 4.0
    t1 = th["theorem1"]
    ax.plot([r ** 2], [1 / r ** 2], ls="", marker="o", ms=5, color=C["spin"])
    ax.plot([t1["recip_tracker"]["psidot2"]], [t1["recip_tracker"]["U2_r2"] / r ** 2], ls="", marker="s", ms=4.5, color=C["recip"])
    A0 = 2.404825557695773
    om = r / A0
    ax.plot([A0 ** 2 * om ** 2 / 2], [t1["sinusoid_J0zero"]["U2"] / om ** 2], ls="", marker="^", ms=5, color=C["sinus"])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("mean-square yaw rate (rad²/s²)", fontsize=7); ax.set_ylabel(r"carousel coefficient $\langle|U|^2\rangle$ (s$^2$)", fontsize=7)
    ax.set_title("heading uncertainty principle", fontsize=7.5)
    ps.panel_label(ax, "a")

    # (b) price floor
    ax = axes[1]
    fx, fy = frontier()
    ax.fill_between(fx, 0, fy, color=ps.GRID, alpha=0.9, lw=0)
    ax.plot(fx, fy, color=ps.INK, lw=1.2)
    AA = np.radians(np.linspace(0, 137.8, 300))
    ax.plot(np.abs(jv(0, AA)), np.degrees(AA) / np.sqrt(2), color=C["sinus"], lw=1.2)
    for Adeg, mk in [(90, "D")]:
        ax.plot([abs(jv(0, np.radians(Adeg)))], [Adeg / np.sqrt(2)], ls="", marker=mk, ms=4.5, color=C["dither"])
    ax.plot([0.0], [np.degrees(np.pi / np.sqrt(3))], ls="", marker="o", ms=5, color=C["spin"])
    ax.plot([t1["recip_tracker"]["c0"]], [t1["recip_tracker"]["rms_dev_deg"]], ls="", marker="s", ms=4.5, color=C["recip"])
    ax.set_xlim(-0.02, 1.0); ax.set_ylim(0, 125)
    ax.set_xlabel("mean resultant of the headings", fontsize=7); ax.set_ylabel("RMS heading deviation (deg)", fontsize=7)
    ax.set_title("price of carouselling", fontsize=7.5)
    ps.panel_label(ax, "b")

    # (c) residual after the update relative to the held course (exact model, tracker headings)
    ax = axes[2]
    cv = th["corridor"]["curves"]
    T = np.array(cv["T"]); hold = np.array(cv["hold"])
    for k, col in [("dither90", C["dither"]), ("recip", C["recip"]), ("spin", C["spin"])]:
        ax.plot(T, np.array(cv[k]) / hold, color=col, lw=1.3)
    ax.axhline(1.0, color=ps.INK3, lw=0.8, ls="--")
    ax.set_xlim(0.5, 12); ax.set_ylim(0, 1.6)
    ax.set_xlabel("dropout length (s)", fontsize=7); ax.set_ylabel("residual drift, carousel / hold", fontsize=7)
    ax.set_title("exact model, simulator parameters", fontsize=7.5)
    ps.panel_label(ax, "c")
    for ax in axes:
        ax.grid(color=ps.GRID, lw=0.5); ax.tick_params(labelsize=6.5)
    handles = [Line2D([], [], ls="", marker="o", ms=4, color=C["rand"], label="random balanced headings"),
               Line2D([], [], color=ps.INK, lw=1.2, label="bound"),
               Patch(color=ps.GRID, label="infeasible"),
               Line2D([], [], color=C["sinus"], lw=1.2, marker="^", ms=4, label="sinusoid"),
               Line2D([], [], color=C["dither"], lw=1.3, marker="D", ms=3.5, label="90° dither"),
               Line2D([], [], color=C["recip"], lw=1.3, marker="s", ms=3.5, label="reciprocating turn"),
               Line2D([], [], color=C["spin"], lw=1.3, marker="o", ms=3.5, label="uniform spin")]
    ps.bottom_legend(fig, handles=handles, labels=[h.get_label() for h in handles], ncol=7, y=0.0, fontsize=6.0)
    ps.save(fig, "optimal_carousel", os.path.join(ROOT, "figures"))
    print("random balanced: n", len(pts), "min product", float(np.min(pts[:, 0] * pts[:, 1])))
