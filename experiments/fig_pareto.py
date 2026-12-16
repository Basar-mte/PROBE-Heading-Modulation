"""Figure 'pareto': drift against heading for the main heading policies flown with the position-state filter on the
same 192 held-out mixed-domain episodes (seeds 777-778). Policies: the exp11 runs (results/eval/pos_*.json) and the
theory-derived carousels of exp17 (c17_main_*.json), which reproduced the never-probing and re-selected-dither
episodes of exp11 exactly. y: relative change of the mean settled drift against never probing, with a 95% paired
bootstrap interval of the ratio of means (10000 resamples, as in exp11_report.py); x: mean per-flight RMS heading
deviation. The remaining policies are in Table 'factorial'. Writes figures/pareto.{pdf,png} and results/pareto.json."""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
EV = os.path.join(ROOT, "results", "eval")
# (file, label, group, label placement: offset in points or a data position for a leader line)
POL = [("pos_never", "never probing", "base", ("pt", 4, 7, "left")),
       ("pos_always_A45", "constant dither", "base", ("pt", 5, 0, "left")),
       ("pos_always_A120", "continuous carousel", "base", ("pt", -5, 0, "right")),
       ("pos_dropdither_sel", "dither", "drop", ("pt", -5, 0, "right")),
       ("pos_gatedT", None, "drop", None),
       ("pos_tworole_tuned", None, "drop", None),
       ("c17_main_spin", "spin", "theory", ("data", 21.0, -63.0, "right")),
       ("c17_main_recip", "reciprocating turn", "theory", ("pt", 5, -3, "left"))]

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from probe import plotstyle as ps
    ps.setup()
    G = {"base": (ps.PALETTE[0], "o", "baselines"), "drop": (ps.PALETTE[1], "s", "dropout-confined policies"),
         "theory": (ps.PALETTE[6], "^", "theory-derived carousels")}
    ref = np.asarray(json.load(open(os.path.join(EV, "pos_never.json")))["per_episode"]["drift_settled"], float)
    out = []
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for f, lab, g, pl in POL:
        d = json.load(open(os.path.join(EV, f + ".json")))
        assert d["seeds"] == [777, 778] and d["n"] == 192, f
        x = np.asarray(d["per_episode"]["drift_settled"], float)
        h = float(np.mean(d["per_episode"]["yaw_dev_rms_deg"]))
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(x), (10000, len(x)))
        r = 100 * (x[idx].mean(1) / ref[idx].mean(1) - 1)
        y = 100 * (x.mean() / ref.mean() - 1)
        lo, hi = np.percentile(r, [2.5, 97.5])
        out.append(dict(policy=f, heading=h, drift=float(x.mean()), rel=float(y), lo=float(lo), hi=float(hi)))
        c, m, _ = G[g]
        ax.errorbar(h, y, yerr=None if f == "pos_never" else [[y - lo], [hi - y]], fmt=m, color=c, ms=4.5, lw=0.9,
                    capsize=1.8, mec="white", mew=0.5, zorder=3)
        if lab and pl[0] == "pt":
            ax.annotate(lab, (h, y), xytext=pl[1:3], textcoords="offset points", va="center", ha=pl[3], fontsize=7,
                        color=ps.INK2)
        elif lab:
            ax.annotate(lab, (h, y), xytext=pl[1:3], textcoords="data", va="center", ha=pl[3], fontsize=7, color=ps.INK2,
                        arrowprops=dict(arrowstyle="-", lw=0.5, color=ps.INK3, shrinkA=1, shrinkB=3))
    ax.axhline(0, color=ps.INK3, lw=0.7, zorder=1)
    ax.set_xlabel("heading deviation, RMS per flight (deg)")
    ax.set_ylabel("change in settled drift (%)")
    ax.set_xlim(-3, 92)
    ax.set_ylim(-70, 15)
    handles = [Line2D([], [], ls="none", marker=G[k][1], color=G[k][0], ms=4.5, label=G[k][2]) for k in G]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=6.5, handletextpad=0.2,
               columnspacing=0.8, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    ps.save(fig, "pareto", os.path.join(ROOT, "figures"))
    json.dump(out, open(os.path.join(ROOT, "results", "pareto.json"), "w"), indent=1)
    for r in out:
        print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()})
