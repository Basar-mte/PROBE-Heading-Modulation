"""Figures for the information law: identifiability, direction law, frequency.
Reads results/exp1_information.json and, if present, results/exp2_summary.json.
Style: no numbers inside figures, one-row legend below each figure, no overlaps."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter
from probe import plotstyle as ps

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIG = os.path.join(ROOT, "figures")
res = json.load(open(os.path.join(ROOT, "results", "exp1_information.json")))
exp2 = None
p2 = os.path.join(ROOT, "results", "exp2_summary.json")
if os.path.exists(p2):
    exp2 = json.load(open(p2))
ps.setup()

# ------------------------------------------------------------------ identifiability per manoeuvre
man = res["manoeuvres"]
order = ["hover", "straight 0.7 m/s", "lateral 0.3 m/s", "rotation 0.5 rad/s", "offset turn",
         "dither 15 deg", "dither 30 deg", "dither 60 deg", "dither 30 deg moving", "dither 30 + lateral"]
labels = ["hover", "straight flight", "lateral excursion", "slow rotation", "offset turn",
          "dither 15°", "dither 30°", "dither 60°", "dither 30°, moving", "dither 30° + lateral"]
family = ["const", "const", "const", "rot", "rot", "dith", "dith", "dith", "dith", "both"]
fam_col = {"const": ps.PALETTE[0], "rot": ps.PALETTE[2], "dith": ps.PALETTE[1], "both": ps.PALETTE[5]}
fam_name = {"const": "constant heading", "rot": "rotation", "dith": "heading dither", "both": "dither + lateral"}
prior = res["setup"]["prior_std"]
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.9), gridspec_kw=dict(width_ratios=[1.35, 1, 1]))
y = np.arange(len(order))[::-1]
ax = axes[0]
dirs = [man[m]["dir_std_deg"] for m in order]
ax.barh(y, dirs, color=[fam_col[f] for f in family], height=0.62)
ax.set_yticks(y); ax.set_yticklabels(labels)
ax.set_xlabel("wind direction std after 4 s (deg)")
ax.axvline(30.1, color=ps.INK3, lw=0.9, ls="--")
ax.set_xlim(0, 34)
ax = axes[1]
for i, (key, col) in enumerate([("b_x", ps.PALETTE[3]), ("k_y", ps.PALETTE[6])]):
    v = np.array([man[m]["std"][key] for m in order]) / prior[{"b_x": 2, "k_y": 5}[key]]
    ax.barh(y + (0.17 if i == 0 else -0.17), v, height=0.32, color=col)
ax.set_yticks(y); ax.set_yticklabels([])
ax.set_xlim(0, 1.08)
ax.set_xlabel("posterior / prior std")
ax = axes[2]
ev = np.array([sorted(man[m]["eig_F6"])[:3] for m in order])
ev = np.maximum(ev, 1e-4)
eig_cols = [ps.PALETTE[7], ps.PALETTE[4], ps.PALETTE[2]]
for i, col in enumerate(eig_cols):
    ax.barh(y + 0.22 - 0.22 * i, ev[:, i], height=0.2, color=col)
ax.set_xscale("log"); ax.set_xlim(1e-4, 3e3)
ax.set_xticks([1e-4, 1e-2, 1, 1e2]); ax.set_xticklabels(["0", "$10^{-2}$", "1", "$10^{2}$"])
ax.set_yticks(y); ax.set_yticklabels([])
ax.set_xlabel("smallest eigenvalues of F(w, b, k)")
handles = [Line2D([], [], color=ps.INK3, ls="--", lw=0.9), Patch(color=ps.PALETTE[3]), Patch(color=ps.PALETTE[6])] +           [Patch(color=c) for c in eig_cols]
lab = ["prior", "bias b", "drag k (lateral axis)", "smallest eigenvalue", "2nd eigenvalue", "3rd eigenvalue"]
ps.bottom_legend(fig, handles, lab, ncol=6, fontsize=6.8)
fig.align_xlabels(axes)
fig.tight_layout(rect=(0, 0.08, 1, 1))
ps.save(fig, "identifiability", FIG)

# ------------------------------------------------------------------ direction law
d = res["direction_vs_A"]
A = np.array(d["A_deg"])
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
ax = axes[0]
ax.plot(A, d["small_A"], color=ps.INK, ls="--", lw=1.1, label="small-amplitude law")
ax.plot(A, d["closed_form"], color=ps.INK, lw=1.6, label="closed form (mean resultant length)")
ax.plot(A, d["exact_full"], color=ps.PALETTE[0], lw=1.6, label="exact Cramér–Rao bound, 8 parameters, with prior")
if exp2 is not None:
    mc = exp2["mc_vs_crlb"]
    ti = mc["t_eval"].index(2.0)
    ax.plot(mc["A_deg"], [r[ti] for r in mc["dir_rms_crlb"]], "s", color=ps.PALETTE[0], ms=3.8, mec="white", mew=0.5,
            label="bound on the flown trajectories")
    ax.plot(mc["A_deg"], [r[ti] for r in mc["dir_rms_mc"]], "o", color=ps.PALETTE[1], ms=4.8, mec="white", mew=0.6,
            label="UKF Monte Carlo, 2 s")
ax.axvline(d["J0_knee_deg"], color=ps.INK3, lw=0.9, ls=":", label=r"$J_0(A)=0$ (138°)")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("dither amplitude $A$ (deg)"); ax.set_ylabel("wind direction std (deg)")
ax.set_xticks([2, 5, 10, 20, 50, 100, 180]); ax.set_xticklabels(["2", "5", "10", "20", "50", "100", "180"])
ax.set_yticks([1, 3, 10, 30, 100]); ax.set_yticklabels(["1", "3", "10", "30", "100"]); ax.yaxis.set_minor_formatter(NullFormatter()); ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_ylim(1, 100)
ax.set_title("2 s window, 100 Hz, k = 0.3, σ = 0.8 m/s², |w| = 1.5 m/s", fontsize=7, color=ps.INK2)
ax = axes[1]
dT = res["direction_vs_T"]
T = np.array(dT["T_s"])
ax.plot(T, dT["closed_form"], color=ps.INK, lw=1.6)
ax.plot(T, dT["exact_full"], color=ps.PALETTE[0], lw=1.6)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks([0.5, 1, 2, 5, 10, 30]); ax.set_xticklabels(["0.5", "1", "2", "5", "10", "30"])
ax.set_yticks([3, 10, 30, 100]); ax.set_yticklabels(["3", "10", "30", "100"]); ax.yaxis.set_minor_formatter(NullFormatter()); ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel("window length (s)"); ax.set_ylabel("wind direction std (deg)")
ax.set_title("30° dither at 0.5 Hz", fontsize=7, color=ps.INK2)
ps.bottom_legend(fig, ncol=3, fontsize=6.8)
fig.tight_layout(rect=(0, 0.16, 1, 1))
ps.save(fig, "direction_law", FIG)

# ------------------------------------------------------------------ frequency and the wind correlation time
ric = res["riccati"]
f = np.array(ric["f_hz"])
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw=dict(width_ratios=[1.4, 1]))
ax = axes[0]
taus = ric["tau_w"]
for i, tau in enumerate(taus):
    col = ps.SEQ(0.25 + 0.75 * i / (len(taus) - 1))
    ax.plot(f, np.sqrt(ric["Pw"][i]), color=col, lw=1.5, label=f"$\\tau_w$ = {tau:g} s")
ax.axvspan(0.25, 1.0, color=ps.GRID, alpha=0.7, lw=0, label="feasible band on the vehicle")
ax.set_xscale("log")
ax.set_xticks([0.03, 0.1, 0.3, 1, 3]); ax.set_xticklabels(["0.03", "0.1", "0.3", "1", "3"]); ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel("dither frequency (Hz)"); ax.set_ylabel("steady-state wind std (m/s)")
ax.set_xlim(0.025, 4)
ax.set_title("30° dither, gusts 0.4 m/s, periodic Riccati steady state", fontsize=7, color=ps.INK2)
ax = axes[1]
for i, c in enumerate(ric["price_c"]):
    col = ps.PALETTE[[0, 1, 2][i]]
    ax.plot(taus, ric["opt_hz_priced"][i], "o-", color=col, ms=4, mec="white", mew=0.5)
    ax.text(taus[-1] * 1.15, ric["opt_hz_priced"][i][-1], f"price {c}", fontsize=6.5, color=ps.INK2, va="center")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(0.4, 40)
ax.set_xticks([0.5, 1, 2, 4, 8, 16]); ax.set_xticklabels(["0.5", "1", "2", "4", "8", "16"])
ax.set_yticks([0.03, 0.1, 0.3, 1]); ax.set_yticklabels(["0.03", "0.1", "0.3", "1"]); ax.yaxis.set_minor_formatter(NullFormatter()); ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel(r"wind correlation time $\tau_w$ (s)"); ax.set_ylabel("priced optimal frequency (Hz)")
ax.set_title("optimum with price $\\propto (A\\omega)^2$", fontsize=7, color=ps.INK2)
ps.bottom_legend(fig, ncol=7, fontsize=6.8)
fig.tight_layout(rect=(0, 0.13, 1, 1))
ps.save(fig, "frequency", FIG)
print("saved identifiability, direction_law, frequency")
