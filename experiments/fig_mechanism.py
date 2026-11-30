"""Carouselling figure from exp9 (drag-only control) and exp9b (frozen-states control).
(a) squared drift at the end of the dropout against the squared mean resultant length of the dropout headings,
    normal filter, with the linear law c0 + c1 rho_d^2 fitted per condition;
(b) paired drift change from a 90 deg in-dropout dither (no pre-dropout probe) for the three filters;
(c) wind error at the end of the dropout without and with that dither (normal and frozen filters)."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from probe import plotstyle as ps
from probe.stats import paired_summary

ROOT = os.path.join(os.path.dirname(__file__), "..")
r9 = json.load(open(os.path.join(ROOT, "results", "exp9_discriminate.json")))
r9b = json.load(open(os.path.join(ROOT, "results", "exp9b_frozen.json")))
ps.setup()
GEO = {"straight": ps.PALETTE[0], "turn": ps.PALETTE[1]}
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.45), gridspec_kw=dict(width_ratios=[1.25, 1.0, 0.9]))

# (a) law
ax = axes[0]
fits = {}
for g in ["straight", "turn"]:
    for pre, mk in [(0, "o"), (45, "s")]:
        ks = [f"{g}/normal/pre{pre}/during{d}" for d in [0, 30, 60, 90, 120]]
        x = np.array([r9[k]["mean_rho"] for k in ks]) ** 2
        y = np.array([r9[k]["mean_meas"] for k in ks])
        A = np.c_[np.ones_like(x), x]; c, *_ = np.linalg.lstsq(A, y, rcond=None)
        r2 = 1 - np.sum((y - A @ c) ** 2) / np.sum((y - y.mean()) ** 2)
        fits[f"{g}/pre{pre}"] = dict(c0=float(c[0]), c1=float(c[1]), r2=float(r2))
        xx = np.linspace(0, 1, 50)
        ax.plot(xx, c[0] + c[1] * xx, color=GEO[g], lw=1.0, ls="-" if pre == 0 else "--", alpha=0.8, zorder=1)
        ax.plot(x, y, mk, ms=4.8, color=GEO[g], mec="white", mew=0.6, zorder=3)
ax.set_xlim(0, 1.02); ax.set_ylim(0, None)
ax.set_xlabel("squared heading resultant\n" + r"over the dropout, $\rho_d^2$")
ax.set_ylabel(r"mean squared drift (m$^2$)")
ax.text(0.03, 0.97, r"$E|\delta p|^2=a_0+a_1\rho_d^2$",
        transform=ax.transAxes, va="top", ha="left", fontsize=7, color=ps.INK2)

# (b) discriminating tests
ax = axes[1]
rows = []
for fi, (label, src, filt) in enumerate([("normal\nfilter", r9, "normal"), ("states frozen\nin dropout", r9b, "frozen"), ("no inertial\nmemory", r9, "dragonly")]):
    for gi, g in enumerate(["straight", "turn"]):
        a = src[f"{g}/{filt}/pre0/during0"]["drift"]; b = src[f"{g}/{filt}/pre0/during90"]["drift"]
        s = paired_summary(a, b)
        rel, lo, hi = s["rel"], 100 * s["ci"][0] / s["ref_mean"], 100 * s["ci"][1] / s["ref_mean"]
        xpos = fi + (gi - 0.5) * 0.36
        ax.bar(xpos, rel, width=0.32, color=GEO[g], edgecolor="white", linewidth=0.6, zorder=2)
        ax.errorbar(xpos, rel, yerr=[[rel - lo], [hi - rel]], color=ps.INK2, lw=0.8, capsize=2, zorder=3)
        rows.append(dict(filter=filt, geometry=g, rel=rel, lo=lo, hi=hi))
ax.axhline(0, color=ps.INK3, lw=0.8)
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["normal", "frozen\nstates", "no inertial\nmemory"])
ax.set_ylabel("drift change, 90° dither (%)")

# (c) information gained during the dropout (straight segment, where the dither is the only heading change)
ax = axes[2]
info = []
xt, xl = [], []
for fi, filt in enumerate(["normal", "frozen"]):
    for di, dur in enumerate([0, 90]):
        r = r9b[f"straight/{filt}/pre0/during{dur}"]
        rel = 100 * (np.asarray(r["werr_end"]) - np.asarray(r["werr_start"])) / np.mean(r["werr_start"])
        m = rel.mean(); rng = np.random.default_rng(0)
        bs = np.array([rng.choice(rel, len(rel)).mean() for _ in range(4000)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        xpos = fi * 1.0 + (di - 0.5) * 0.4
        ax.bar(xpos, m, width=0.34, color=GEO["straight"], alpha=0.45 if dur == 0 else 1.0, edgecolor="white", linewidth=0.6, zorder=2)
        ax.errorbar(xpos, m, yerr=[[m - lo], [hi - m]], color=ps.INK2, lw=0.8, capsize=2, zorder=3)
        xt.append(xpos); xl.append("no\ndither" if dur == 0 else "90°\ndither")
        info.append(dict(filter=filt, geometry="straight", during=dur, rel=float(m), lo=float(lo), hi=float(hi)))
ax.axhline(0, color=ps.INK3, lw=0.8)
ax.set_xticks(xt); ax.set_xticklabels(xl, fontsize=6.3)
for fi, lab in enumerate(["normal", "frozen states"]):
    ax.text(fi, -0.30, lab, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7, color=ps.INK2)
ax.set_xlim(-0.6, 1.6)
ax.set_ylabel("wind error change, straight (%)")

handles = [Patch(color=GEO["straight"], label="straight segment"), Patch(color=GEO["turn"], label="90° turn in the dropout"),
           Line2D([], [], marker="o", ls="-", color=ps.INK2, mec="white", label="no probe before the dropout"),
           Line2D([], [], marker="s", ls="--", color=ps.INK2, mec="white", label="45° probe before the dropout")]
ps.finish(fig, "carousel", os.path.join(ROOT, "figures"), handles=handles, labels=[h.get_label() for h in handles], bottom=0.10)
json.dump(dict(fits=fits, tests=rows, info=info), open(os.path.join(ROOT, "results", "carousel_fig.json"), "w"), indent=1)
print(json.dumps(fits, indent=1)); print(json.dumps(rows, indent=1)); print(json.dumps(info, indent=1))
