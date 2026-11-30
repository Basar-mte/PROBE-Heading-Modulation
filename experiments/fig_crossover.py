"""Figure 'crossover': (a) residual drift after the reacquisition update, dithering against holding the course, as a
function of the dropout length in dither periods (exact model, simulator parameters); (b) crossover length against
dither amplitude: the law T* = kappa(A) 2 pi / w_max(A), the exact model at the simulator's parameters and the spread over
the 81-point parameter grid of exp15; (c) the corridor experiment (exp13, position-state filter, 90 deg dither) with the
exact model's prediction. Writes figures/crossover.{pdf,png} and results/crossover_figure.json."""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
NOM = dict(q=0.0025, se=0.085, tau=5.0, sb=0.03, se0=0.03)
AMPS = [30, 45, 60, 75, 90, 105, 120, 135]


def ratio_curve(A_deg, n_per=5.0, step=0.02):
    from probe.recovery_theory import residual_exact, omega_max
    A = np.radians(A_deg); om = omega_max(A); P = 2 * np.pi / om
    x = np.arange(0.1, n_per + 1e-9, step)
    h = np.array([residual_exact(v * P, lambda t: 0 * t, NOM["sb"], NOM["se"], NOM["se0"], NOM["tau"], NOM["q"], dt=P / 100)[0] for v in x])
    d = np.array([residual_exact(v * P, lambda t: A * np.sin(om * t), NOM["sb"], NOM["se"], NOM["se0"], NOM["tau"], NOM["q"], dt=P / 100)[0] for v in x])
    return A_deg, x.tolist(), h.tolist(), d.tolist(), P


if __name__ == "__main__":
    from multiprocessing import Pool
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from probe import plotstyle as ps
    from probe.recovery_theory import crossover, omega_max, residual_exact
    with Pool(8) as p:
        rc = p.map(ratio_curve, AMPS)
    curves = {a: dict(x=x, h=h, d=d, P=P) for a, x, h, d, P in rc}
    Tstar = {}
    for a, c in curves.items():
        x = np.array(c["x"])
        Tstar[a] = crossover(np.array(c["h"]), np.array(c["d"]), x * c["P"], c["P"])
    klim = {int(k): v for k, v in json.load(open(os.path.join(ROOT, "results", "exp15_kappa_limit.json"))).items()}
    g = json.load(open(os.path.join(ROOT, "results", "exp15_crossover.json")))["grid"]
    kgrid = {a: [r["exact"] * omega_max(np.radians(a)) / (2 * np.pi) for r in g if r["A"] == a] for a in (60, 90, 120)}
    ex = json.load(open(os.path.join(ROOT, "results", "exp13_recover_mechanism.json")))
    cor = []
    rng = np.random.default_rng(0)
    for rad in ex["radii"]:
        h = np.array(ex["cells"][f"{rad}|ukf_pos|False|True"]["settled"]); d = np.array(ex["cells"][f"{rad}|ukf_pos|True|True"]["settled"])
        T = float(np.mean(ex["cells"][f"{rad}|ukf_pos|False|True"]["drop_s"]))
        idx = rng.integers(0, len(h), (10000, len(h)))
        r = d[idx].mean(1) / h[idx].mean(1) - 1
        cor.append(dict(T=T, rel=100 * (d.mean() / h.mean() - 1), lo=100 * np.percentile(r, 2.5), hi=100 * np.percentile(r, 97.5)))
    A90 = np.radians(90); om90 = omega_max(A90)
    TT = np.arange(0.5, 10.01, 0.05)
    th = [100 * (np.sqrt(residual_exact(T, lambda t: A90 * np.sin(om90 * t), NOM["sb"], NOM["se"], NOM["se0"], NOM["tau"], NOM["q"])[0] /
                         residual_exact(T, lambda t: 0 * t, NOM["sb"], NOM["se"], NOM["se0"], NOM["tau"], NOM["q"])[0]) - 1) for T in TT]
    json.dump(dict(Tstar_nominal=Tstar, kappa_limit=klim, kappa_grid={a: [min(v), max(v)] for a, v in kgrid.items()},
                   corridor=cor, theory_90=dict(T=TT.tolist(), rel=th)),
              open(os.path.join(ROOT, "results", "crossover_figure.json"), "w"), indent=1)

    ps.setup()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
    fig.subplots_adjust(left=0.075, right=0.99, top=0.9, bottom=0.3, wspace=0.36)
    cols = {60: ps.PALETTE[0], 90: ps.PALETTE[2], 120: ps.PALETTE[1]}
    ax = axes[0]
    for a in (60, 90, 120):
        c = curves[a]
        r = np.array(c["d"]) / np.array(c["h"])
        ax.plot(c["x"], r, color=cols[a], lw=1.3)
    ax.axhline(1.0, color=ps.INK3, lw=0.8, ls="--")
    ax.set_yscale("log")
    ax.set_xlabel("dropout length (dither periods)", fontsize=7); ax.set_ylabel("residual, dither / hold", fontsize=7)
    ax.set_title("collapse onto dither periods", fontsize=7.5)
    ps.panel_label(ax, "a")

    ax = axes[1]
    aa = np.linspace(30, 135, 106)
    kk = np.interp(aa, sorted(klim), [klim[k] for k in sorted(klim)])
    ax.plot(aa, [2 * np.pi * k / omega_max(np.radians(a)) for a, k in zip(aa, kk)], color=ps.INK, lw=1.2)
    for a in (60, 90, 120):
        P = 2 * np.pi / omega_max(np.radians(a))
        ax.plot([a, a], [min(kgrid[a]) * P, max(kgrid[a]) * P], color=ps.INK3, lw=3.0, alpha=0.6, solid_capstyle="butt")
    ax.plot(AMPS, [Tstar[a] for a in AMPS], ls="", marker="o", ms=3.2, color=ps.PALETTE[1])
    ax.set_xlabel("dither amplitude (deg)", fontsize=7); ax.set_ylabel("crossover length (s)", fontsize=7)
    ax.set_title("crossover law", fontsize=7.5)
    ps.panel_label(ax, "b")

    ax = axes[2]
    ax.plot(TT, th, color=ps.INK, lw=1.2)
    ax.errorbar([c["T"] for c in cor], [c["rel"] for c in cor], yerr=[[c["rel"] - c["lo"] for c in cor], [c["hi"] - c["rel"] for c in cor]],
                fmt="s", ms=3.2, color=ps.PALETTE[2], ecolor=ps.PALETTE[2], elinewidth=0.9, capsize=1.5)
    ax.axhline(0.0, color=ps.INK3, lw=0.8, ls="--")
    ax.axvline(Tstar[90], color=ps.INK3, lw=0.8, ls=":")
    ax.set_xlabel("dropout length (s)", fontsize=7); ax.set_ylabel("settled drift, dither vs hold (%)", fontsize=7)
    ax.set_title("corridor, 90° dither", fontsize=7.5)
    ps.panel_label(ax, "c")
    for ax in axes:
        ax.grid(color=ps.GRID, lw=0.5); ax.tick_params(labelsize=6.5)
    from matplotlib.ticker import FuncFormatter, NullFormatter, LogLocator
    axes[0].yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); axes[0].yaxis.set_minor_formatter(NullFormatter())
    handles = [Line2D([], [], color=cols[60], lw=1.3, label="60°"), Line2D([], [], color=cols[90], lw=1.3, label="90°"),
               Line2D([], [], color=cols[120], lw=1.3, label="120°"),
               Line2D([], [], color=ps.INK, lw=1.2, label="crossover law / exact model"),
               Line2D([], [], color=ps.INK3, lw=3.0, alpha=0.6, label="range over parameter grid"),
               Line2D([], [], ls="", marker="o", ms=3.2, color=ps.PALETTE[1], label="exact, simulator parameters"),
               Line2D([], [], ls="", marker="s", ms=3.2, color=ps.PALETTE[2], label="corridor flights")]
    ps.bottom_legend(fig, handles=handles, labels=[h.get_label() for h in handles], ncol=7, y=0.0, fontsize=6.0)
    ps.save(fig, "crossover", os.path.join(ROOT, "figures"))
    print("T* nominal:", {a: round(v, 2) for a, v in Tstar.items()})
    print("T*/P nominal:", {a: round(Tstar[a] * omega_max(np.radians(a)) / (2 * np.pi), 2) for a in AMPS})
    print("corridor:", [(round(c["T"], 2), round(c["rel"], 1), round(c["lo"]), round(c["hi"])) for c in cor])
