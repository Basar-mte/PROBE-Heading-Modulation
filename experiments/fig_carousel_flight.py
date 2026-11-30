"""Figure 'carousel_flight': the pre-registered optimal-carousel experiment.
(a) corridor, position-state filter: change of the mean settled drift against holding the course, by dropout length,
    with 95 % paired bootstrap intervals (64 paired flights per point) and the exact model (dashed);
(b) corridor at 5.8 s: position-estimate error at the end of the flight without and with a 0.5 % gyro scale factor;
(c) mixed domain, seeds 777-782 pooled (576 paired flights): change against never probing of the mean settled drift and
    of the CVaR_0.9 of the task cost, with 95 % bootstrap intervals.
Writes figures/carousel_flight.{pdf,png}."""
import os, sys, json, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
EV = os.path.join(ROOT, "results", "eval")


def rel_ci(a, b, stat=np.mean, nb=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (nb, len(a)))
    r = stat(b[idx], axis=1) / stat(a[idx], axis=1) - 1
    return 100 * (stat(b[None, :], axis=1)[0] / stat(a[None, :], axis=1)[0] - 1), 100 * np.percentile(r, 2.5), 100 * np.percentile(r, 97.5)


def cvar90(X, axis=1):
    X = np.atleast_2d(X)
    k = max(1, math.ceil(0.1 * X.shape[1] - 1e-9))
    return np.sort(X, axis=1)[:, -k:].mean(1)


def load(name, key):
    if key == "task":   # task cost of the paper: minus the return (price of looking plus path error)
        return -np.asarray(json.load(open(os.path.join(EV, name + ".json")))["per_episode"]["ret"], float)
    return np.asarray(json.load(open(os.path.join(EV, name + ".json")))["per_episode"][key], float)


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from probe import plotstyle as ps
    ps.setup()
    C = dict(dither=ps.PALETTE[2], spin=ps.PALETTE[6], recip=ps.PALETTE[3], hold=ps.PALETTE[0], never=ps.PALETTE[0])
    cor = json.load(open(os.path.join(ROOT, "results", "exp17_corridor.json")))["cells"]
    th = json.load(open(os.path.join(ROOT, "results", "exp17_theory.json")))["corridor"]["curves"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55))
    fig.subplots_adjust(left=0.075, right=0.99, top=0.9, bottom=0.31, wspace=0.42)

    ax = axes[0]
    T = np.array(th["T"]); hold = np.array(th["hold"])
    off = dict(dither=-0.12, spin=0.0, recip=0.12)
    for pol in ("dither", "recip", "spin"):
        key = "dither90" if pol == "dither" else pol
        ax.plot(T, 100 * (np.sqrt(np.array(th[key]) / hold) - 1), color=C[pol], lw=0.9, ls="--", alpha=0.8)
        xs, ys, lo, hi = [], [], [], []
        for rad in (1.0, 2.0, 3.0, 4.5):
            a = np.array(cor[f"{rad}|hold|0.0"]["settled"]); b = np.array(cor[f"{rad}|{pol}|0.0"]["settled"])
            r, l, h = rel_ci(a, b)
            xs.append(np.mean(cor[f"{rad}|hold|0.0"]["drop_s"]) + off[pol]); ys.append(r); lo.append(r - l); hi.append(h - r)
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="o", ms=3.2, color=C[pol], ecolor=C[pol], elinewidth=0.9, capsize=1.5)
    ax.axhline(0, color=ps.INK3, lw=0.8, ls=":")
    ax.set_xlim(0.8, 9.5); ax.set_ylim(-75, 45)
    ax.set_xlabel("dropout length (s)", fontsize=7); ax.set_ylabel("settled drift vs holding course (%)", fontsize=7)
    ax.set_title("corridor flights", fontsize=7.5)
    ps.panel_label(ax, "a")

    ax = axes[1]
    pols = ("hold", "dither", "recip", "spin")
    for i, pol in enumerate(pols):
        for j, sc in enumerate(("0.0", "0.005")):
            v = np.array(cor[f"3.0|{pol}|{sc}"]["end_err"])
            rng = np.random.default_rng(1)
            bs = v[rng.integers(0, len(v), (5000, len(v)))].mean(1)
            x = i + (j - 0.5) * 0.36
            ax.bar(x, v.mean(), width=0.34, color=C[pol], alpha=0.45 if j == 0 else 1.0, lw=0)
            ax.errorbar(x, v.mean(), yerr=[[v.mean() - np.percentile(bs, 2.5)], [np.percentile(bs, 97.5) - v.mean()]], fmt="none",
                        ecolor=ps.INK2, elinewidth=0.8, capsize=1.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(["hold", "dither", "recip.", "spin"], fontsize=6.5)
    ax.set_ylabel("position error at end of flight (m)", fontsize=7)
    ax.set_title("gyro scale-factor error", fontsize=7.5)
    ax.grid(axis="x", visible=False)
    ps.panel_label(ax, "b")

    ax = axes[2]
    P = {pol: np.concatenate([load(f"c17_{g}_{pol}", "drift_settled") for g in ("main", "fresh", "confirm")]) for pol in ("never", "dither", "spin", "recip")}
    Cc = {pol: np.concatenate([load(f"c17_{g}_{pol}", "task") for g in ("main", "fresh", "confirm")]) for pol in ("never", "dither", "spin", "recip")}
    for i, pol in enumerate(("dither", "recip", "spin")):
        r, l, h = rel_ci(P["never"], P[pol])
        ax.errorbar(i - 0.12, r, yerr=[[r - l], [h - r]], fmt="o", ms=3.6, color=C[pol], ecolor=C[pol], elinewidth=0.9, capsize=1.5)
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(P["never"]), (10000, len(P["never"])))
        rr = cvar90(Cc[pol][idx]) / cvar90(Cc["never"][idx]) - 1
        r2 = 100 * (cvar90(Cc[pol])[0] / cvar90(Cc["never"])[0] - 1)
        ax.errorbar(i + 0.12, r2, yerr=[[r2 - 100 * np.percentile(rr, 2.5)], [100 * np.percentile(rr, 97.5) - r2]], fmt="s", ms=3.6,
                    mfc="white", color=C[pol], ecolor=C[pol], elinewidth=0.9, capsize=1.5)
    ax.axhline(0, color=ps.INK3, lw=0.8, ls=":")
    ax.set_xticks(range(3)); ax.set_xticklabels(["dither", "recip.", "spin"], fontsize=6.5)
    ax.set_ylabel("change vs never probing (%)", fontsize=7)
    ax.set_title("mixed domain, 576 flights", fontsize=7.5)
    ax.grid(axis="x", visible=False)
    ps.panel_label(ax, "c")
    for ax in axes:
        ax.tick_params(labelsize=6.5)
    handles = [Line2D([], [], color=C["dither"], marker="o", ms=3.2, lw=1.0, label="90° dither"),
               Line2D([], [], color=C["recip"], marker="o", ms=3.2, lw=1.0, label="reciprocating turn"),
               Line2D([], [], color=C["spin"], marker="o", ms=3.2, lw=1.0, label="uniform spin"),
               Line2D([], [], color=ps.INK2, ls="--", lw=0.9, label="exact model"),
               Patch(color=ps.INK3, alpha=0.45, label="no scale error"), Patch(color=ps.INK3, label="0.5 % scale error"),
               Line2D([], [], ls="", marker="o", ms=3.4, color=ps.INK2, label="mean drift"),
               Line2D([], [], ls="", marker="s", ms=3.4, mfc="white", color=ps.INK2, label="worst-tenth task cost")]
    ps.bottom_legend(fig, handles=handles, labels=[h.get_label() for h in handles], ncol=8, y=0.0, fontsize=5.8)
    ps.save(fig, "carousel_flight", os.path.join(ROOT, "figures"))
