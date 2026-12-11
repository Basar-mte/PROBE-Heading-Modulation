"""Figure 'nano_real': the nano-quadrotor constants on two real Crazyflie airframes, and the held-course recovery law.
NanoBench (Crazyflie 2.1, 40.85 g; results/exp20_nanobench.json) and the IDSIA benchmark (Crazyflie 2.1 Brushless,
45 g; results/exp21_idsia.json), against the simulator's assumptions.
(a) drag model: body-plane specific force (each flight's intercept removed) against body-plane velocity, binned means
    (circles body x, squares body y), fitted lines, and the simulator's nominal k
(b) drag coefficient per flight and axis, against the simulator's per-episode range and robustness settings
(c) body-fixed error at zero airspeed per flight, against the central 90 % of the simulator's prior
(d) accelerometer noise as an equivalent white 100 Hz sigma against the averaging time, with the simulator's swept band
    and EuRoC's ADIS16448 by the same method
(e) recovery at a held course (NanoBench): mean squared open-loop drift, uncalibrated and calibrated, what is left after
    the correction dp - (T/2) dv, and the white-noise floor q T^3/12 per axis
Writes figures/nano_real.{pdf,png}."""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from probe import plotstyle as ps
    ps.setup()
    NB = json.load(open(os.path.join(ROOT, "results", "exp20_nanobench.json")))
    ID = json.load(open(os.path.join(ROOT, "results", "exp21_idsia.json")))
    S = NB["simulator"]
    C = dict(nb=ps.PALETTE[0], id=ps.PALETTE[1], eu=ps.INK2, sim=ps.INK3, raw=ps.PALETTE[6], cal=ps.PALETTE[3], corr=ps.PALETTE[2])
    SETS = (("nb", NB), ("id", ID))
    fig, axes = plt.subplots(1, 5, figsize=(7.0, 2.35))
    fig.subplots_adjust(left=0.055, right=0.995, top=0.88, bottom=0.33, wspace=0.62)
    lab = 6.4
    rng = np.random.default_rng(0)

    def sim_k_bands(ax):
        ax.axhspan(*S["k_episode"], color=ps.GRID, lw=0, zorder=0)
        for band in (S["k_low"], S["k_high"]):
            ax.axhspan(*band, facecolor="none", edgecolor=C["sim"], hatch="////", lw=0, zorder=0)
        ax.axhline(S["k_nominal"], color=C["sim"], lw=1.0, ls="--")

    # (a) drag model
    ax = axes[0]
    for key, E in SETS:
        for i, (a, mk) in enumerate((("x", "o"), ("y", "s"))):
            b = E["drag"]["bins"][a]; v = np.array(b["v"]); f = np.array(b["f"])
            ax.plot(v, f, mk, ms=2.6, color=C[key], mfc="white" if a == "y" else C[key], mew=0.8)
            vv = np.linspace(v.min(), v.max(), 10)
            ax.plot(vv, -E["drag"]["k"][i] * vv, color=C[key], lw=0.9)
    vv = np.linspace(-1.6, 1.6, 10)
    ax.plot(vv, -S["k_nominal"] * vv, color=C["sim"], lw=1.0, ls="--")
    ax.set_xlabel("body-plane velocity (m/s)", fontsize=lab); ax.set_ylabel("specific force (m/s²)", fontsize=lab)
    ax.set_title("drag model", fontsize=7.2); ps.panel_label(ax, "a")

    # (b) drag coefficient per flight
    ax = axes[1]
    sim_k_bands(ax)
    for j, (key, E, i) in enumerate((("nb", NB, 0), ("nb", NB, 1), ("id", ID, 0), ("id", ID, 1))):
        kk = np.array([E["per_flight"][n]["k"][i] for n in E["per_flight"]], float); kk = kk[np.isfinite(kk)]
        ax.plot(j + 0.17 * rng.uniform(-1, 1, len(kk)), kk, "o" if i == 0 else "s", ms=2.0, color=C[key], alpha=0.75,
                mfc=C[key] if i == 0 else "white", mew=0.6)
        ax.plot([j - 0.32, j + 0.32], [np.median(kk)] * 2, color=ps.INK, lw=1.1)
    ax.set_xlim(-0.7, 3.7); ax.set_ylim(0.0, 0.65)
    ax.set_xticks([0.5, 2.5]); ax.set_xticklabels(["CF 2.1", "Brushless"])
    ax.set_ylabel(r"drag coefficient $k$ (1/s)", fontsize=lab)
    ax.set_title("drag per flight", fontsize=7.2); ps.panel_label(ax, "b")

    # (c) body-fixed error at zero airspeed, against the simulator's prior (Rayleigh, per-axis std acc_bias0)
    ax = axes[2]
    sb = S["acc_bias0_per_axis"]
    ax.axhspan(sb * np.sqrt(-2 * np.log(0.95)), sb * np.sqrt(-2 * np.log(0.05)), color=ps.GRID, lw=0, zorder=0)
    ax.axhline(sb * np.sqrt(2), color=C["sim"], lw=1.0, ls="--")
    for j, (key, E) in enumerate(SETS):
        off = np.array([np.linalg.norm(E["per_flight"][n]["intercept"]) for n in E["per_flight"]])
        ax.plot(j + 0.17 * rng.uniform(-1, 1, len(off)), off, "o", ms=2.0, color=C[key], alpha=0.75, mec="none")
        ax.plot([j - 0.32, j + 0.32], [np.median(off)] * 2, color=ps.INK, lw=1.1)
    ax.set_xlim(-0.7, 1.7); ax.set_ylim(0, 0.42)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["CF 2.1", "Brushless"])
    ax.set_ylabel("body-fixed error (m/s²)", fontsize=lab)
    ax.set_title("accelerometer bias", fontsize=7.2); ps.panel_label(ax, "c")

    # (d) noise against the averaging time
    ax = axes[3]
    ax.axhspan(*S["sigma_swept"], color=ps.GRID, lw=0, zorder=0)
    ax.axhline(S["sigma_nominal"], color=C["sim"], lw=1.0, ls="--")
    series = [("nb", NB["noise"]["batch"], "o"), ("id", ID["noise"]["batch"], "o")]
    if "euroc_same_method" in NB["noise"]:
        series.append(("eu", NB["noise"]["euroc_same_method"]["batch"], "s"))
    for key, b, mk in series:
        B = np.array(sorted(float(x) for x in b)); s = np.array([b[str(x)]["sigma_eq"] for x in B])
        ax.semilogx(B, s, mk + "-", ms=2.6, lw=1.0, color=C[key])
    ax.set_ylim(0, 0.9)
    ax.set_xlabel("averaging time (s)", fontsize=lab); ax.set_ylabel(r"equivalent $\sigma$ at 100 Hz (m/s²)", fontsize=lab)
    ax.set_title("accelerometer noise", fontsize=7.2); ps.panel_label(ax, "d")

    # (e) recovery at a held course (NanoBench)
    ax = axes[4]
    Ts = np.array([1.0, 2.0, 4.0, 6.0, 8.0]); R = NB["recovery"]
    ax.loglog(Ts, [R["raw"][str(T)]["dp2"] for T in Ts], "o-", ms=2.6, lw=1.0, color=C["raw"])
    ax.loglog(Ts, [R["calibrated"][str(T)]["dp2"] for T in Ts], "s-", ms=2.6, lw=1.0, color=C["cal"])
    ax.loglog(Ts, [R["raw"][str(T)]["corr2"] for T in Ts], "^-", ms=2.8, lw=1.0, color=C["corr"])
    ax.loglog(Ts, [R["raw"][str(T)]["floor_pred"] for T in Ts], color=ps.INK, lw=1.0, ls="--")
    ax.set_xticks([1, 2, 4, 8]); ax.set_xticklabels(["1", "2", "4", "8"]); ax.minorticks_off()
    ax.set_xlabel("dropout length $T$ (s)", fontsize=lab); ax.set_ylabel("mean squared drift (m²)", fontsize=lab)
    ax.set_title("held-course recovery", fontsize=7.2); ps.panel_label(ax, "e")
    for ax in axes:
        ax.tick_params(labelsize=5.9)
    handles = [Line2D([], [], color=C["nb"], marker="o", ms=3, lw=1, label="Crazyflie 2.1"),
               Line2D([], [], color=C["id"], marker="o", ms=3, lw=1, label="Crazyflie 2.1 Brushless"),
               Line2D([], [], color=C["eu"], marker="s", ms=3, lw=1, label="EuRoC"),
               Line2D([], [], color=C["sim"], lw=1, ls="--", label="simulator nominal"), Patch(color=ps.GRID, label="simulated range"),
               Patch(facecolor="none", edgecolor=C["sim"], hatch="////", lw=0, label="robustness runs"),
               Line2D([], [], color=C["raw"], marker="o", ms=3, lw=1, label="uncalibrated"),
               Line2D([], [], color=C["cal"], marker="s", ms=3, lw=1, label="calibrated"),
               Line2D([], [], color=C["corr"], marker="^", ms=3, lw=1, label="after correction"),
               Line2D([], [], color=ps.INK, lw=1, ls="--", label="white-noise floor")]
    ps.bottom_legend(fig, handles=handles, labels=[h.get_label() for h in handles], ncol=10, y=0.0, fontsize=5.0, handlelength=1.4)
    ps.save(fig, "nano_real", os.path.join(ROOT, "figures"))
    print("saved figures/nano_real")
