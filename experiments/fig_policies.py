"""Policy comparison figures: Pareto fronts, per-environment comparison,
learning curves, the map of where probing pays, ablations.
Reads results/eval/*.json, results/rl/*/train_log.json, results/exp3_map.json."""
import sys, os, json, glob
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from probe import plotstyle as ps

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIG = os.path.join(ROOT, "figures")
EVAL = os.path.join(ROOT, "results", "eval")
ps.setup()


def load(name):
    p = os.path.join(EVAL, name + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def paired_ci(a, b, n_boot=2000, seed=0):
    """Mean difference b - a with bootstrap CI over paired episodes."""
    a, b = np.asarray(a), np.asarray(b)
    n = min(len(a), len(b))
    d = b[:n] - a[:n]
    rng = np.random.default_rng(seed)
    bs = np.array([rng.choice(d, n).mean() for _ in range(n_boot)])
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def paired_ratio_ci(a, b, n_boot=2000, seed=0):
    """Relative change mean(b)/mean(a) - 1 with a paired bootstrap CI (episodes resampled jointly); bounded below by -1."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = min(len(a), len(b)); a, b = a[:n], b[:n]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (n_boot, n))
    r = b[idx].mean(1) / a[idx].mean(1) - 1.0
    return b.mean() / a.mean() - 1.0, np.percentile(r, 2.5), np.percentile(r, 97.5)


# ------------------------------------------------------------------ fronts on the common task
families = {
    "never": (["never"], ps.METHOD["never"], "o", "never"),
    "always": (["always_A20", "always_A45", "always_A90"], ps.METHOD["always"], "s", "always"),
    "analytic": (["analytic_lam3", "analytic_lam10", "analytic_lam30", "analytic_lam100", "analytic_lam300"], ps.METHOD["analytic"], "D", "diagonal rule"),
    "analytic_full": (["analyticfull_lam10", "analyticfull_lam30", "analyticfull_lam100", "analyticfull_lam300"], ps.METHOD["analytic_full"], "v", "full-cov. rule"),
    "dropdither": (["dropdither_A60", "dropdither_A75", "dropdither_A90", "dropdither_A105", "dropdither_A120"], ps.METHOD["dropdither"], "h", "dropout dither"),
    "tworole": (["tworole_tuned"], ps.METHOD["tworole"], "P", "two-role rule"),
}
agents = sorted(glob.glob(os.path.join(EVAL, "agent_*.json")))
agent_rows = {}
for p in agents:
    d = json.load(open(p))
    tag = d["name"].replace("agent_", "")
    agent_rows[tag] = d
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.7))
for key, (names, col, mk, lab) in families.items():
    xs, ys, zs, ws = [], [], [], []
    for nm in names:
        d = load(nm)
        if d is None:
            continue
        s = d["summary"]
        xs.append(s["yaw_dev_rms_deg"][0]); ys.append(s["drift_total"][0]); zs.append(s["path_rms"][0]); ws.append(s["probe_cost"][0])
    if not xs:
        continue
    axes[0].plot(xs, ys, marker=mk, color=col, lw=1.2 if len(xs) > 1 else 0, ms=5, mec="white", mew=0.6, label=lab)
    axes[1].plot(xs, zs, marker=mk, color=col, lw=1.2 if len(xs) > 1 else 0, ms=5, mec="white", mew=0.6)
    axes[2].plot(ws, zs, marker=mk, color=col, lw=1.2 if len(xs) > 1 else 0, ms=5, mec="white", mew=0.6)
v1_tags = [t for t in agent_rows if t.startswith("res_b075_s")]
v2_tags = [t for t in agent_rows if t.startswith("v2_s")]
for tags, col, mk, lab in [(v1_tags, ps.METHOD["rl_first"], "*", "learned, first"),
                            (v2_tags, ps.METHOD["rl"], "*", "learned, improved")]:
    pts = []
    for t in tags:
        s = agent_rows[t]["summary"]
        pts.append((s["yaw_dev_rms_deg"][0], s["drift_total"][0], s["path_rms"][0], s["probe_cost"][0]))
    if pts:
        pts = np.array(sorted(pts))
        axes[0].plot(pts[:, 0], pts[:, 1], marker=mk, color=col, lw=0, ms=7, mec="white", mew=0.6, label=lab)
        axes[1].plot(pts[:, 0], pts[:, 2], marker=mk, color=col, lw=0, ms=7, mec="white", mew=0.6)
        axes[2].plot(pts[:, 3], pts[:, 2], marker=mk, color=col, lw=0, ms=7, mec="white", mew=0.6)
axes[0].set_xlabel("heading deviation from course, RMS (deg)"); axes[0].set_ylabel("drift per flight (m)")
axes[1].set_xlabel("heading deviation from course, RMS (deg)"); axes[1].set_ylabel("path error, RMS (m)")
axes[2].set_xlabel("price of looking (reward units per s)"); axes[2].set_ylabel("path error, RMS (m)")
axes[2].set_xscale("symlog", linthresh=0.05)
ps.bottom_legend(fig, fontsize=6.6)
fig.tight_layout(rect=(0, 0.09, 1, 1))
ps.save(fig, "fronts", FIG)

# ------------------------------------------------------------------ per-environment comparison
envs = ["lab", "warehouse", "forest", "urban", "shoreline"]
short_titles = {"lab": "indoor\narena", "warehouse": "ware-\nhouse", "forest": "forest", "urban": "urban\ncanyon", "shoreline": "shore-\nline"}
env_titles = {"lab": "indoor arena", "warehouse": "warehouse aisles", "forest": "forest", "urban": "urban canyon", "shoreline": "shoreline"}
pols = [("always45", ps.METHOD["always"], "always 45°"), ("analytic30", ps.METHOD["analytic"], "diagonal rule"),
        ("analyticfull30", ps.METHOD["analytic_full"], "full-cov. rule"), ("dropdither", ps.METHOD["dropdither"], "dropout dither"),
        ("tworole", ps.METHOD["tworole"], "two-role rule"), ("agent_res_b075_s0", ps.METHOD["rl_first"], "learned, first"),
        ("agent_v2_s0", ps.METHOD["rl"], "learned, improved")]
pols = [p for p in pols if any(load(f"env_{e}_{p[0]}") is not None for e in envs)]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw=dict(width_ratios=[1.35, 1.0]))
x = np.arange(len(envs))
wbar = 0.84 / max(len(pols), 1)
for j, (pn, col, lab) in enumerate(pols):
    rel, lo, hi, head = [], [], [], []
    for e in envs:
        d, d0 = load(f"env_{e}_{pn}"), load(f"env_{e}_never")
        if d is None or d0 is None:
            rel.append(np.nan); lo.append(0); hi.append(0); head.append(np.nan); continue
        a, b = d0["per_episode"]["drift_total"], d["per_episode"]["drift_total"]
        m, l, h = paired_ratio_ci(a, b)
        rel.append(100 * m); lo.append(100 * (m - l)); hi.append(100 * (h - m))
        head.append(d["summary"]["yaw_dev_rms_deg"][0])
    xpos = x + (j - (len(pols) - 1) / 2) * wbar
    axes[0].bar(xpos, rel, wbar * 0.9, color=col, yerr=[lo, hi], error_kw=dict(lw=0.6, capsize=1.2, ecolor=ps.INK2), label=lab)
    axes[1].bar(xpos, head, wbar * 0.9, color=col)
axes[0].axhline(0, color=ps.INK3, lw=0.8)
axes[0].set_ylabel("drift change vs never (%)")
axes[1].set_ylabel("heading deviation, RMS (deg)")
for ax in axes:
    ax.set_xticks(x); ax.set_xticklabels([short_titles[e] for e in envs], fontsize=6.8)
ps.bottom_legend(fig, fontsize=6.6)
fig.tight_layout(rect=(0, 0.1, 1, 1))
ps.save(fig, "environments", FIG)

# ------------------------------------------------------------------ learning curves
def group_logs(prefix):
    Ls = []
    for p in sorted(glob.glob(os.path.join(ROOT, "results", "rl", prefix + "*", "train_log.json"))):
        Ls.append(json.load(open(p)))
    return Ls


def smooth(y, k=5):
    y = np.asarray(y, float)
    if len(y) < k:
        return y
    return np.convolve(np.pad(y, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")


groups = [("res_b075_s", ps.METHOD["rl_first"], "-", "first residual"), ("abs_b075_s", ps.INK3, "-", "from scratch"),
          ("v2_s", ps.METHOD["rl"], "-", "improved residual"), ("v2nopair_s", ps.METHOD["rl"], "--", "without paired reward"),
          ("v2noshape_s", ps.METHOD["rl"], ":", "without shaping")]
if any(group_logs(g[0]) for g in groups):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5))
    for prefix, col, ls_, lab in groups:
        Ls = group_logs(prefix)
        if not Ls:
            continue
        n = min(len(L) for L in Ls)
        for ax, key, sm in [(axes[0], "drift", True), (axes[2], "ret", True)]:
            Y = np.array([smooth([r[key] for r in L[:n]]) if sm else [r[key] for r in L[:n]] for L in Ls])
            ep = np.arange(n)
            ax.plot(ep, Y.mean(0), color=col, ls=ls_, lw=1.3, label=lab if key == "drift" else None)
            if len(Ls) > 1:
                ax.fill_between(ep, Y.min(0), Y.max(0), color=col, alpha=0.12, lw=0)
        ev = [[(r["epoch"], r["eval_drift"]) for r in L[:n] if "eval_drift" in r] for L in Ls]
        m = min(len(e) for e in ev)
        if m:
            E = np.array([[v for _, v in e[:m]] for e in ev]); ex = [x for x, _ in ev[0][:m]]
            axes[1].plot(ex, E.mean(0), color=col, ls=ls_, lw=1.3, marker="o", ms=3, mec="white", mew=0.5)
        if prefix == "v2_s":
            Y = np.array([smooth([r["twin_drift"] for r in L[:n]]) for L in Ls])
            axes[0].plot(np.arange(n), Y.mean(0), color=ps.INK2, lw=0.9, ls="-.", label="base rule, same flights")
    axes[0].set_ylabel("drift per training flight (m)"); axes[1].set_ylabel("drift on 32 validation flights (m)")
    axes[2].set_ylabel("task return per flight")
    for ax in axes:
        ax.set_xlabel("epoch (48 flights each)")
    ps.bottom_legend(fig, fontsize=6.6)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    ps.save(fig, "learning_curves", FIG)

# ------------------------------------------------------------------ map of where probing pays
pm2 = os.path.join(ROOT, "results", "exp3_map_v2.json")
pm = pm2 if os.path.exists(pm2) else os.path.join(ROOT, "results", "exp3_map.json")
if os.path.exists(pm):
    rows = json.load(open(pm))
    import pandas as pd
    df = pd.DataFrame(rows)
    full = pm == pm2 and set(df.policy) >= {"dropdither", "tworole"}
    pols_map = ([("always45", "always 45°"), ("analytic30", "diagonal rule μ=30"), ("dropdither", "dither only in dropouts"), ("tworole", "two-role rule")]
                if full else [("always45", "always 45°"), ("analytic30", "diagonal rule μ=30")])
    if len(df):
        piv = {}
        for pol, _ in pols_map:
            a = df[df.policy == "never"].set_index(["path", "speed", "sigma_g", "tau_w"])["drift"]
            b = df[df.policy == pol].set_index(["path", "speed", "sigma_g", "tau_w"])["drift"]
            piv[pol] = (1 - b / a).dropna()
        if full:
            fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.4), layout="constrained"); axes = axes.ravel()
        else:
            fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), layout="constrained")
        for ax, (pol, title) in zip(axes, pols_map):
            s = piv[pol]
            paths = ["corridor", "winding"]
            speeds = sorted(df.speed.unique()); gusts = sorted(df.sigma_g.unique()); taus = sorted(df.tau_w.unique())
            cols = [(g, t) for g in gusts for t in taus]
            rowsl = [(p, v) for p in paths for v in speeds]
            M = np.full((len(rowsl), len(cols)), np.nan)
            for i, (p, v) in enumerate(rowsl):
                for j, (g, t) in enumerate(cols):
                    try:
                        M[i, j] = s.loc[(p, v, g, t)]
                    except KeyError:
                        pass
            vmax = max(35.0, 100 * max(float(piv[p_].max()) for p_, _ in pols_map))
            im = ax.imshow(M * 100, cmap=ps.SEQ, vmin=0, vmax=vmax, aspect="auto")
            ax.set_xticks(range(len(cols))); ax.set_xticklabels([f"gusts {g}\nτ {t:g} s" for g, t in cols], fontsize=6)
            ax.set_yticks(range(len(rowsl))); ax.set_yticklabels([f"{p}, {v} m/s" for p, v in rowsl], fontsize=6)
            ax.set_title(title, fontsize=7.5, color=ps.INK2)
            ax.grid(False)
            ax.tick_params(length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
        for ax in axes[1::2]:
            ax.set_yticklabels([])
        cb = fig.colorbar(im, ax=list(axes), orientation="horizontal", fraction=0.04, pad=0.03, aspect=50, shrink=0.6)
        cb.set_label("drift reduction against never probing in the same cell (%)", fontsize=7)
        cb.ax.tick_params(labelsize=6.5)
        cb.outline.set_visible(False)
        ps.save(fig, "map", FIG)
print("saved fronts, environments, learning_curves, map (where data exist)")
