"""Estimator figures: spectrum, convergence, step/drift/sensitivity.
Reads results/exp2_estimator.npz and results/exp2_summary.json.
Style: one-row legend below each figure, no numbers inside figures, no overlaps."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
from scipy.special import j1, jv
from probe import plotstyle as ps

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIG = os.path.join(ROOT, "figures")
Z = np.load(os.path.join(ROOT, "results", "exp2_estimator.npz"))
S = json.load(open(os.path.join(ROOT, "results", "exp2_summary.json")))
ps.setup()
AMP = {"passive": ("passive, no dither", ps.PALETTE[0]), "dither15": ("dither 15°", ps.AMP_RAMP(0.12)),
       "dither30": ("dither 30°", ps.AMP_RAMP(0.38)), "dither60": ("dither 60°", ps.AMP_RAMP(0.64)),
       "dither90": ("dither 90°", ps.AMP_RAMP(0.92)), "dither30+lat": ("dither 30° + lateral", ps.PALETTE[5])}

# ------------------------------------------------------------------ spectrum under dither (lock-in view)
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
ax = axes[0]
t = np.arange(2000) * 0.01
yaw = np.degrees(Z["spec/dither30/yaw_t"])
acc = Z["spec/dither30/acc_t"]
ax.plot(t[:800], acc[:800, 1], color=ps.PALETTE[1], lw=0.6, label="body-y specific force")
ax.set_ylabel("specific force (m/s²)")
ax.set_xlabel("time (s)")
ax2 = ax.twinx()
ax2.plot(t[:800], yaw[:800], color=ps.INK, lw=1.2, label="heading")
ax2.set_ylabel("heading (deg)", color=ps.INK2)
ax2.grid(False)
ax2.spines["right"].set_visible(True)
ax.set_title("30° dither at 0.5 Hz in a 1.5 m/s wind", fontsize=7, color=ps.INK2)
from scipy.signal import welch
ymax_all = 0.0
for ax, key, title in [(axes[1], "passive", "spectrum without dither"), (axes[2], "dither30", "spectrum with 30° dither")]:
    # no detrending: the DC bin is where wind and bias coincide without a dither
    a_t = Z[f"spec/{key}/acc_t"]
    f, Pxx = welch(a_t[:, 0], fs=100.0, nperseg=1000, detrend=False)
    _, Pyy = welch(a_t[:, 1], fs=100.0, nperseg=1000, detrend=False)
    sel = f <= 2.2
    ax.semilogy(f[sel], Pxx[sel], color=ps.PALETTE[0], lw=1.0, label="body x")
    ax.semilogy(f[sel], Pyy[sel], color=ps.PALETTE[1], lw=1.0, label="body y")
    ymax_all = max(ymax_all, Pxx[sel].max(), Pyy[sel].max())
    ax.set_xlim(0, 2.2)
    ax.set_xlabel("frequency (Hz)")
    ax.set_title(title, fontsize=7, color=ps.INK2)
    if key == "dither30":
        ax.axvline(0.5, color=ps.INK3, lw=0.8, ls=":", label=r"dither frequency $\omega$ and $2\omega$")
        ax.axvline(1.0, color=ps.INK3, lw=0.8, ls=":")
axes[1].set_ylabel("PSD ((m/s²)²/Hz)")
for ax in axes[1:]:
    ax.set_ylim(1e-4, ymax_all * 3)
ps.bottom_legend(fig, ncol=5, fontsize=6.8)
fig.tight_layout(rect=(0, 0.12, 1, 1))
ps.save(fig, "spectrum", FIG)

# ------------------------------------------------------------------ convergence passive vs dither
fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.3), sharex=True)
for col, regime in enumerate(["steady", "gusty"]):
    for key in ["passive", "dither15", "dither30", "dither60", "dither90"]:
        base = f"conv/{regime}/{key}"
        if base + "/t" not in Z:
            continue
        t = Z[base + "/t"]
        lab, c = AMP[key]
        axes[0, col].plot(t, Z[base + "/dir_rms_deg"], color=c, lw=1.4, label=lab if col == 0 else None)
        axes[1, col].plot(t, Z[base + "/w_err_rms"], color=c, lw=1.4)
        axes[1, col].plot(t, Z[base + "/sqrtPw_med"], color=c, lw=0.8, ls=":")
    axes[0, col].set_title({"steady": "steady wind, gusts 0.1 m/s", "gusty": "gusty wind, gusts 0.4 m/s"}[regime],
                           fontsize=7.5, color=ps.INK2)
    axes[0, col].set_yscale("log"); axes[0, col].set_ylim(2.5, 60)
    axes[0, col].set_yticks([3, 5, 10, 20, 50]); axes[0, col].set_yticklabels(["3", "5", "10", "20", "50"])
    axes[0, col].yaxis.set_minor_formatter(NullFormatter())
    axes[1, col].set_ylim(0, 0.9)
    axes[1, col].set_xlabel("time (s)")
    axes[0, col].set_xlim(0, 30)
axes[0, 0].set_ylabel("wind direction RMS error (deg)")
axes[1, 0].set_ylabel("wind speed RMS error (m/s)")
axes[1, 0].plot([], [], color=ps.INK2, lw=1.4, label="solid: RMS error")
axes[1, 0].plot([], [], color=ps.INK2, lw=0.8, ls=":", label="dotted: filter's own std")
ps.bottom_legend(fig, ncol=7, fontsize=6.8)
fig.tight_layout(rect=(0, 0.07, 1, 1), h_pad=0.8)
ps.save(fig, "convergence", FIG)

# ------------------------------------------------------------------ step, drag drift, sensitivity
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6))
ax = axes[0]
for key in ["passive", "dither30", "dither90"]:
    base = f"step/{key}"
    if base + "/t" in Z:
        lab, c = AMP[key]
        ax.plot(Z[base + "/t"], Z[base + "/dir_rms_deg"], color=c, lw=1.4, label=lab)
ax.axvline(15, color=ps.INK3, lw=0.8, ls="--", label="wind direction steps by 90°")
ax.set_yscale("log"); ax.set_ylim(2.5, 100)
ax.set_yticks([3, 10, 30, 100]); ax.set_yticklabels(["3", "10", "30", "100"])
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel("time (s)"); ax.set_ylabel("wind direction RMS error (deg)")
ax.set_title("re-acquisition after a wind shift", fontsize=7, color=ps.INK2)
ax = axes[1]
for key, lab, c in [("dither30", "dither 30°", ps.AMP_RAMP(0.38)), ("dither30+lat", "dither 30° + lateral", ps.PALETTE[5])]:
    base = f"kdrift/{key}"
    if base + "/t" in Z:
        ax.plot(Z[base + "/t"], Z[base + "/k_err_med"], color=c, lw=1.4)
        ax.plot(Z[base + "/t"], Z[base + "/sqrtPk_med"], color=c, lw=0.8, ls=":")
ax.set_xlabel("time (s)"); ax.set_ylabel("drag coefficient error (1/s)")
ax.set_title("k drifting by 25 % over the flight", fontsize=7, color=ps.INK2)
ax = axes[2]
sens = S["sensitivity"]
ks = [0.15, 0.3, 0.5]
for sa, mk, lab_sa in [(0.3, "o", "σ = 0.3 m/s²"), (0.8, "s", "σ = 0.8 m/s²")]:
    for name, c in [("passive", ps.PALETTE[0]), ("dither30", ps.AMP_RAMP(0.38))]:
        v = [sens[f"sa{sa}_k{k_}_{name}"]["dir_rms_15s"] for k_ in ks]
        ax.plot(ks, v, marker=mk, color=c, lw=1.2, ms=4, mec="white", mew=0.5,
                label=lab_sa if name == "passive" else None)
ax.set_xlabel("drag coefficient k (1/s)"); ax.set_ylabel("direction RMS error at 15 s (deg)")
ax.set_yscale("log"); ax.set_yticks([3, 10, 30]); ax.set_yticklabels(["3", "10", "30"]); ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_title("sensitivity to k and accelerometer noise", fontsize=7, color=ps.INK2)
h, l = axes[0].get_legend_handles_labels()
h2, l2 = axes[2].get_legend_handles_labels()
h2 = [Line2D([], [], color=ps.INK2, marker="o", lw=0, ms=4), Line2D([], [], color=ps.INK2, marker="s", lw=0, ms=4)]
h3 = [Line2D([], [], color=ps.PALETTE[5], lw=1.4), Line2D([], [], color=ps.INK2, lw=0.8, ls=":")]
l3 = ["dither 30° + lateral probe", "dotted: filter std"]
ps.bottom_legend(fig, h + h3 + h2, l + l3 + l2, ncol=4, fontsize=6.8)
fig.tight_layout(rect=(0, 0.17, 1, 1))
ps.save(fig, "step_drift_sensitivity", FIG)
print("saved spectrum, convergence, step_drift_sensitivity")
