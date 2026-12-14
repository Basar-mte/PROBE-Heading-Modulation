"""Figure 'crossover_caps': panels (a) and (b) as in fig_crossover.py (exact model; crossover law), and (c) the crossover
test at three yaw-rate caps (exp22): change of the mean settled drift, dither against holding the course, against the
dropout length in dither periods, with 95% paired bootstrap intervals, and the model's registered predictions.
Writes figures/crossover_caps.{pdf,png}."""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")

if __name__ == "__main__":
    from multiprocessing import Pool
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from probe import plotstyle as ps
    from probe.recovery_theory import crossover, omega_max
    from fig_crossover import ratio_curve, AMPS
    with Pool(8) as p:
        rc = p.map(ratio_curve, AMPS)
    curves = {a: dict(x=x, h=h, d=d, P=P) for a, x, h, d, P in rc}
    Tstar = {a: crossover(np.array(c["h"]), np.array(c["d"]), np.array(c["x"]) * c["P"], c["P"]) for a, c in curves.items()}
    klim = {int(k): v for k, v in json.load(open(os.path.join(ROOT, "results", "exp15_kappa_limit.json"))).items()}
    g = json.load(open(os.path.join(ROOT, "results", "exp15_crossover.json")))["grid"]
    kgrid = {a: [r["exact"] * omega_max(np.radians(a)) / (2 * np.pi) for r in g if r["A"] == a] for a in (60, 90, 120)}
    S = json.load(open(os.path.join(ROOT, "results", "exp22_summary.json")))["rows"]
    Pr = json.load(open(os.path.join(ROOT, "results", "exp22_crossover_caps_prediction.json")))

    ps.setup()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
    fig.subplots_adjust(left=0.075, right=0.99, top=0.9, bottom=0.3, wspace=0.36)
    cols = {60: ps.PALETTE[0], 90: ps.PALETTE[2], 120: ps.PALETTE[1]}
    ax = axes[0]
    for a in (60, 90, 120):
        c = curves[a]
        ax.plot(c["x"], np.array(c["d"]) / np.array(c["h"]), color=cols[a], lw=1.3)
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
    ccol = {2.0: ps.PALETTE[6], 3.0: ps.PALETTE[3], 4.0: ps.PALETTE[4]}
    off = {2.0: -0.07, 3.0: 0.0, 4.0: 0.07}
    lo_ts = min(v["T_star_periods"] for v in Pr["caps"].values()); hi_ts = max(v["T_star_periods"] for v in Pr["caps"].values())
    ax.axvspan(lo_ts, hi_ts, color=ps.INK3, alpha=0.18, lw=0)
    for c in (2.0, 3.0, 4.0):
        rr = sorted([r for r in S.values() if r["cap"] == c], key=lambda r: r["mult"])
        m = np.array([r["mult"] for r in rr])
        ax.plot(m, [r["pred"] for r in rr], color=ccol[c], lw=0.9, ls="--")
        ax.errorbar(m + off[c], [r["rel"] for r in rr], yerr=[[r["rel"] - r["lo"] for r in rr], [r["hi"] - r["rel"] for r in rr]],
                    fmt="o", ms=3.0, color=ccol[c], ecolor=ccol[c], elinewidth=0.9, capsize=1.5)
    ax.axhline(0.0, color=ps.INK3, lw=0.8, ls="--")
    ax.set_xticks([0.75, 1.0, 1.5, 2.0, 3.0]); ax.set_xticklabels(["0.75", "1", "1.5", "2", "3"])
    ax.set_xlabel("dropout length (dither periods)", fontsize=7); ax.set_ylabel("settled drift, dither vs hold (%)", fontsize=7)
    ax.set_title("flights at three yaw-rate limits", fontsize=7.5)
    ps.panel_label(ax, "c")
    for ax in axes:
        ax.grid(color=ps.GRID, lw=0.5); ax.tick_params(labelsize=6.5)
    from matplotlib.ticker import FuncFormatter, NullFormatter, LogLocator
    axes[0].yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); axes[0].yaxis.set_minor_formatter(NullFormatter())
    handles = [Line2D([], [], color=cols[60], lw=1.3, label="60°"), Line2D([], [], color=cols[90], lw=1.3, label="90°"),
               Line2D([], [], color=cols[120], lw=1.3, label="120°"),
               Line2D([], [], color=ps.INK, lw=1.2, label="crossover law"),
               Line2D([], [], color=ps.INK3, lw=3.0, alpha=0.6, label="parameter grid"),
               Line2D([], [], ls="", marker="o", ms=3.2, color=ps.PALETTE[1], label="exact model"),
               Line2D([], [], ls="", marker="o", ms=3.0, color=ccol[2.0], label="2 rad/s"),
               Line2D([], [], ls="", marker="o", ms=3.0, color=ccol[3.0], label="3 rad/s"),
               Line2D([], [], ls="", marker="o", ms=3.0, color=ccol[4.0], label="4 rad/s"),
               Line2D([], [], color=ps.INK3, lw=0.9, ls="--", label="registered prediction")]
    ps.bottom_legend(fig, handles=handles, labels=[h.get_label() for h in handles], ncol=5, y=0.0, fontsize=6.0)
    ps.save(fig, "crossover_caps", os.path.join(ROOT, "figures"))
    print("saved crossover_caps")
