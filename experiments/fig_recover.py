"""Figure 'recoverability': (a) Proposition 2 extended to a Gauss-Markov attitude error, residual drift after the
reacquisition update against dropout length, holding the course or dithering; (b) the controlled corridor
experiment (exp13); (c) calibration of the filter's own prediction on held-out flights (exp12).
Writes figures/recoverability.{pdf,png} and results/recoverability_theory.json."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from probe import plotstyle as ps

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIG = os.path.join(ROOT, "figures")
A_sel = json.load(open(os.path.join(ROOT, "results", "recover", "tune2.json")))["best"]["pos_dropdither_A"]["A"]
Q = 0.5 ** 2 * 0.01          # white specific-force noise density (m^2/s^3): sigma = 0.5 m/s^2 per 100 Hz sample
SE, TAU = 0.085, 5.0         # slow attitude error: 0.5 deg equivalent, correlation time 5 s
SB, SE0 = 0.03, 0.03         # residual bias and attitude-error std at the dropout onset (filter posterior, representative)


def residual(T, psi, sb=SB, se=SE, se0=SE0, tau=TAU, q=Q, dt=0.02):
    """Per-axis variance of the position error at reacquisition, uncorrected and after the minimum-variance
    correction from the velocity error the returning flow reveals (linear-Gaussian, complex planar notation)."""
    n = max(int(round(T / dt)), 2); t = (np.arange(n) + 0.5) * (T / n); h = T / n
    u = np.exp(1j * psi(t))
    a = np.exp(-1.0 / tau)
    ti, tj = np.meshgrid(t, t, indexing="ij")
    C = sb ** 2 + se0 ** 2 * a ** (ti + tj) + se ** 2 * (a ** np.abs(ti - tj) - a ** (ti + tj))
    wv, wp = np.full(n, h), (T - t) * h
    Vp = np.real((wp * u) @ C @ np.conj(wp * u)) + q * T ** 3 / 3
    Vv = np.real((wv * u) @ C @ np.conj(wv * u)) + q * T
    Cpv = (wp * u) @ C @ np.conj(wv * u) + q * T ** 2 / 2
    return Vp - abs(Cpv) ** 2 / Vv, Vp


Ad = np.radians(A_sel)
om = min(np.pi, 4.0 / Ad, np.sqrt(20.0 / Ad))
TT = np.linspace(1.0, 16.0, 31)
th = {}
for key, psi in [("hold", lambda t: 0 * t), ("dither", lambda t: Ad * np.sin(om * t))]:
    r = np.array([residual(T, psi) for T in TT])
    th[key] = dict(corrected=np.sqrt(2 * r[:, 0]).tolist(), uncorrected=np.sqrt(2 * r[:, 1]).tolist())   # 2-D RMS
# constant body-fixed error (Proposition 2): holding the course recovers everything but the noise
r0 = np.array([residual(T, lambda t: 0 * t, se=0.0, se0=0.0, sb=np.hypot(SB, SE0)) for T in TT])
th["hold_const"] = dict(corrected=np.sqrt(2 * r0[:, 0]).tolist())
cross = next((float(T) for T, a, b in zip(TT, th["hold"]["corrected"], th["dither"]["corrected"]) if b < 0.9 * a), None)
json.dump(dict(T=TT.tolist(), A_deg=A_sel, params=dict(q=Q, se=SE, tau=TAU, sb=SB, se0=SE0), curves=th, crossover_10pct=cross),
          open(os.path.join(ROOT, "results", "recoverability_theory.json"), "w"), indent=1)

ps.setup()
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55))
fig.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.27, wspace=0.32)
C_HOLD, C_DITH, C_CTRL = ps.INK2, ps.METHOD["dropdither"], ps.PALETTE[0]

ax = axes[0]
ax.plot(TT, th["hold"]["uncorrected"], color=C_HOLD, lw=1.0, ls="--")
ax.plot(TT, th["dither"]["uncorrected"], color=C_DITH, lw=1.0, ls="--")
ax.plot(TT, th["hold"]["corrected"], color=C_HOLD, lw=1.4)
ax.plot(TT, th["dither"]["corrected"], color=C_DITH, lw=1.4)
ax.set_yscale("log")
ax.set_xlabel("dropout length (s)", fontsize=7); ax.set_ylabel("RMS drift (m)", fontsize=7)
ax.set_title("theory", fontsize=7.5)
ps.panel_label(ax, "a")

ex = os.path.join(ROOT, "results", "exp13_recover_mechanism.json")
if os.path.exists(ex):
    d = json.load(open(ex))
    ax = axes[1]
    for est, dith, col, ls, mk in [("ukf", False, C_HOLD, "--", "o"), ("ukf", True, C_DITH, "--", "o"),
                                   ("ukf_pos", False, C_HOLD, "-", "s"), ("ukf_pos", True, C_DITH, "-", "s")]:
        xs, ys, lo, hi = [], [], [], []
        for rad in d["radii"]:
            c = d["cells"][f"{rad}|{est}|{dith}|True"]
            s = np.asarray(c["settled"]); T = np.mean(c["drop_s"])
            rng = np.random.default_rng(0)
            bs = s[rng.integers(0, len(s), (4000, len(s)))].mean(1)
            xs.append(T); ys.append(s.mean()); lo.append(np.percentile(bs, 2.5)); hi.append(np.percentile(bs, 97.5))
        xs, ys = np.array(xs), np.array(ys)
        ax.errorbar(xs, ys, yerr=[ys - np.array(lo), np.array(hi) - ys], color=col, ls=ls, marker=mk, ms=3, lw=1.1, elinewidth=0.7, capsize=1.2)
    ax.set_yscale("log")
    ax.set_xlabel("dropout length (s)", fontsize=7); ax.set_ylabel("mean settled drift (m)", fontsize=7)
    ax.set_title("corridor, one dropout", fontsize=7.5)
    ps.panel_label(ax, "b")

ev = os.path.join(ROOT, "results", "exp12_recover_validation.json")
if os.path.exists(ev):
    d = json.load(open(ev))
    ax = axes[2]
    BINS = [(2, 4), (4, 6), (6, 10), (10, 60)]
    for name, col in [("never", C_HOLD), ("dropdither", C_DITH)]:
        a = {k: np.array([r[k] for r in d[name]]) for k in d[name][0]}
        pred, real, pre, xs = [], [], [], []
        for lo, hi in BINS:
            m = (a["T"] >= lo) & (a["T"] < hi)
            if m.sum() < 3:
                continue
            xs.append(a["T"][m].mean()); pred.append(np.sqrt(a["dPpp"][m].mean())); real.append(np.sqrt(a["set2"][m].mean()))
            pre.append(np.sqrt(a["pre2"][m].mean()))
        ax.plot(xs, real, color=col, marker="s", ms=3, lw=1.3)
        ax.plot(xs, pred, color=col, ls=":", marker="x", ms=3.5, lw=1.0)
        ax.plot(xs, pre, color=col, ls="--", lw=0.9)
    ax.set_yscale("log")
    ax.set_xlabel("dropout length (s)", fontsize=7); ax.set_ylabel("RMS drift per dropout (m)", fontsize=7)
    ax.set_title("prediction, held-out flights", fontsize=7.5)
    ps.panel_label(ax, "c")

from matplotlib.ticker import FuncFormatter, NullFormatter, LogLocator
from matplotlib.patches import Patch
for ax in axes:
    ax.grid(color=ps.GRID, lw=0.5)
    ax.tick_params(labelsize=6.5)
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
C_NEUT = ps.INK3
handles = [Patch(color=C_HOLD, label="hold the course"),
           Patch(color=C_DITH, label=f"dither {A_sel:.0f}° in the dropout"),
           Line2D([], [], color=C_NEUT, lw=1.0, ls="--", label="before correction"),
           Line2D([], [], color=C_NEUT, lw=1.4, label="after correction"),
           Line2D([], [], color=C_NEUT, lw=1.0, ls=":", marker="x", ms=3, label="filter prediction")]
ps.bottom_legend(fig, handles=handles, labels=[h.get_label() for h in handles], ncol=5, y=0.0, fontsize=6.3)
ps.save(fig, "recoverability", FIG)
print("crossover (dither 10% below hold):", cross, "s")
for i in [0, 4, 10, 18, 30]:
    print(f"T={TT[i]:4.1f}  hold {th['hold']['uncorrected'][i]:.3f}->{th['hold']['corrected'][i]:.3f}  dither {th['dither']['uncorrected'][i]:.3f}->{th['dither']['corrected'][i]:.3f}  const-error hold {th['hold_const']['corrected'][i]:.3f}")
