"""Figure 'euroc': the laws on real flight data (EuRoC MAV, results/exp19_euroc.json).
(a) drag model: body-plane specific force against body-plane velocity, binned means, with the least-squares line
(b) information law: mean square of the wind estimate (true wind zero) against 1/(1 - rho^2), binned, with a slope-1 line
(c) carouselling law: mean squared open-loop drift against rho_d^2, uncalibrated accelerometer (its own bias is the
    body-fixed error) and calibrated control, dropouts of 4 and 6 s
(d) recovery: share of the squared drift removed by the correction at reacquisition against the heading imbalance |mu|
Writes figures/euroc.{pdf,png}."""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from probe import plotstyle as ps
    ps.setup()
    E = json.load(open(os.path.join(ROOT, "results", "exp19_euroc.json")))
    C = dict(x=ps.PALETTE[0], y=ps.PALETTE[1], raw4=ps.PALETTE[6], raw6=ps.PALETTE[3], cal=ps.INK3)
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.3))
    fig.subplots_adjust(left=0.06, right=0.995, top=0.88, bottom=0.33, wspace=0.42)

    ax = axes[0]
    for a in ("x", "y"):
        b = E["drag"][a]["bins"]; v = np.array(b["v"]); f = np.array(b["f"])
        ax.plot(v, f, "o", ms=3.2, color=C[a])
        vv = np.linspace(v.min(), v.max(), 10)
        ax.plot(vv, -E["drag"][a]["k"] * vv + E["drag"][a]["c"], color=C[a], lw=1.1)
    ax.set_xlabel("body-plane velocity (m/s)", fontsize=6.8); ax.set_ylabel("specific force (m/s²)", fontsize=6.8)
    ax.set_title("drag model", fontsize=7.5); ps.panel_label(ax, "a")

    ax = axes[1]
    bins = E["information"]["bins"]
    x = np.array([b["inv_one_minus_rho2"] for b in bins]); y = np.array([b["empirical"] for b in bins])
    ax.loglog(x, y, "o", ms=3.4, color=ps.PALETTE[2])
    k = np.exp(np.mean(np.log(y) - np.log(x)))
    xx = np.logspace(np.log10(x.min() * 0.8), np.log10(x.max() * 1.2), 10)
    ax.loglog(xx, k * xx, color=ps.INK, lw=1.0)
    ax.set_xlabel(r"$1/(1-\rho^2)$", fontsize=6.8); ax.set_ylabel("wind estimate, mean square", fontsize=6.8)
    ax.set_title("information law", fontsize=7.5); ps.panel_label(ax, "b")

    # (c) squared drift of every flight divided by its own (|beta| T^2/2)^2 (ground-truth bias): the law predicts slope 1
    ax = axes[2]
    for var, T, col, mk in (("raw", "4.0", C["raw4"], "o"), ("raw", "6.0", C["raw6"], "s"), ("calibrated", "6.0", C["cal"], "^")):
        c = E["carousel"][var][T]["normalised"]
        bx, by = np.array(c["bins"]["rho_d2"]), np.array(c["bins"]["y"])
        if len(bx) < 2:
            continue
        ax.plot(bx, by, mk, ms=3.4, color=col)
        if np.isfinite(c["c1"]):
            xx = np.linspace(0, 1, 10); ax.plot(xx, c["c0"] + c["c1"] * xx, color=col, lw=1.0)
    ax.plot([0, 1], [0, 1], color=ps.INK, lw=1.0)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel(r"$\rho_d^2$ of the dropout headings", fontsize=6.8)
    ax.set_ylabel(r"drift$^2$ / $(|\beta|\,T^2/2)^2$", fontsize=6.8)
    ax.set_title("carouselling law", fontsize=7.5); ps.panel_label(ax, "c")

    # (d) recovery, with each window's drift divided by its flight's scale so that no flight dominates
    seqs = sorted(E["sequences"]); bgt = dict(zip(seqs, E["bias_body_plane_rms"]))
    ax = axes[3]
    for var, T, col, mk in (("raw", "4.0", C["raw4"], "o"), ("raw", "6.0", C["raw6"], "s"), ("calibrated", "6.0", C["cal"], "^")):
        w = E["carousel"][var][T]["windows"]
        Tf = float(T); sc = np.array([(bgt[r["seq"]] * Tf * Tf / 2) ** 2 for r in w])
        mu = np.array([r["mu_n"] for r in w]); dp2 = np.array([r["dp2"] for r in w]) / sc; c2 = np.array([r["corr2"] for r in w]) / sc
        qb = np.quantile(mu, np.linspace(0, 1, 6))
        xs, ys = [], []
        for a_, b_ in zip(qb[:-1], qb[1:]):
            sel = (mu >= a_) & (mu <= b_)
            if sel.sum() >= 3:
                xs.append(mu[sel].mean()); ys.append(100 * (1 - c2[sel].mean() / dp2[sel].mean()))
        ax.plot(xs, ys, mk + "-", ms=3.4, lw=1.0, color=col)
    ax.set_xlabel(r"heading imbalance $|\tilde m|/(T^2/4)$", fontsize=6.8); ax.set_ylabel("squared drift recovered (%)", fontsize=6.8)
    ax.set_title("recovery law", fontsize=7.5); ps.panel_label(ax, "d")
    for ax in axes:
        ax.tick_params(labelsize=6.2)
    handles = [Line2D([], [], color=C["x"], marker="o", ms=3, lw=1, label="body x"), Line2D([], [], color=C["y"], marker="o", ms=3, lw=1, label="body y"),
               Line2D([], [], color=ps.PALETTE[2], marker="o", ls="", ms=3, label="flight windows"), Line2D([], [], color=ps.INK, lw=1, label="slope 1"),
               Line2D([], [], color=C["raw4"], marker="o", ms=3, lw=1, label="own bias, 4 s"), Line2D([], [], color=C["raw6"], marker="s", ms=3, lw=1, label="own bias, 6 s"),
               Line2D([], [], color=C["cal"], marker="^", ms=3, lw=1, label="bias calibrated, 6 s")]
    ps.bottom_legend(fig, handles=handles, labels=[h.get_label() for h in handles], ncol=7, y=0.0, fontsize=5.8)
    ps.save(fig, "euroc", os.path.join(ROOT, "figures"))
    print("saved figures/euroc")
