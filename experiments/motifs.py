"""Emergent probing motifs: roll out a policy on fixed episodes and log, per
decision, the commanded dither amplitude together with the hazard, the time to
the next turn, the time since the last turn, the wind uncertainty and the
dropout state. Produces results/motifs_<name>.npz and the motif figure.
Usage: python experiments/motifs.py <agent_tag|analytic30|always45> [N] [seed]"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib.pyplot as plt
from probe.env import ProbeEnv, OBS_NAMES
from probe.baselines import AnalyticRule, Always, Never
from probe.rl.sac import SACLag
from probe import plotstyle as ps

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIG = os.path.join(ROOT, "figures")
name = sys.argv[1] if len(sys.argv) > 1 else "analytic30"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 64
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 4321


def make(name):
    if name.startswith("refaware"):
        from probe.tworole import ReferenceAwareRule
        tuned = json.load(open(os.path.join(ROOT, "results", "tune_rule.json")))["best"]
        return ReferenceAwareRule(**tuned), None, "rule", "full"
    if name.startswith("analytic"):
        return AnalyticRule(lam=float(name.replace("analytic", ""))), None, "rule", "full"
    if name.startswith("always"):
        return Always(A_deg=float(name.replace("always", ""))), None, "rule", "full"
    d = os.path.join(ROOT, "results", "rl", name)
    args = json.load(open(os.path.join(d, "args.json")))
    if args["mode"] == "residual_refaware":
        from probe.tworole import ReferenceAwareRule
        rule, amode = ReferenceAwareRule(**args["rule_params"]), "residual"
    else:
        rule, amode = (AnalyticRule(lam=args["rule_lam"]) if args["mode"] == "residual" else None), args["mode"]
    env0 = ProbeEnv(2, seed=0, rule=rule, action_mode=amode, obs_mode=args["obs"])
    agent = SACLag(env0.obs_dim, env0.act_dim, hidden=args["hidden"])
    agent.load(os.path.join(d, "agent.pt"))
    return rule, agent, amode, args["obs"]


REPLOT = os.environ.get("PROBE_MOTIF_REPLOT") == "1" and os.path.exists(os.path.join(ROOT, "results", f"motifs_{name}.npz"))
is_agent = not name.startswith(("analytic", "always", "refaware"))
if REPLOT:   # figure only, from the saved rollout
    R = dict(np.load(os.path.join(ROOT, "results", f"motifs_{name}.npz")))
else:
    rule, agent, mode, obs_mode = make(name)
    env = ProbeEnv(N, seed=seed, rule=rule, action_mode=mode, obs_mode=obs_mode)
    obs = env.reset()
    I = {n: i for i, n in enumerate(OBS_NAMES)}
    rec = dict(A=[], haz=[], squal=[], d_turn=[], t_since=[], sPw=[], sPdr=[], in_drop=[], t_frac=[], rule_A=[], drop_start=[], ending=[])
    done = False
    prev_drop = np.zeros(N, bool)
    while not done:
        a = agent.act(obs, deterministic=True) if agent is not None else np.zeros((N, 3))
        obs2, r, c, done, info = env.step(a)
        A = env.A_log[-1]
        rec["A"].append(A); rec["haz"].append(obs[:, I["hazard"]]); rec["squal"].append(obs[:, I["squal"]])
        rec["d_turn"].append(obs[:, I["d_turn"]] * 5.0); rec["t_since"].append(obs[:, I["t_since_turn"]] * 10.0)
        rec["sPw"].append(obs[:, I["sPw"]]); rec["sPdr"].append(obs[:, I["sPdr"]]); rec["in_drop"].append(obs[:, I["in_drop"]])
        rec["t_frac"].append(obs[:, I["t_frac"]]); rec["rule_A"].append(obs[:, I["rule_A"]] * env.A_max)
        now_drop = obs2[:, I["in_drop"]] > 0.5
        rec["drop_start"].append(now_drop & ~prev_drop)
        prev_drop = now_drop
        obs = obs2
    R = {k: np.asarray(v) for k, v in rec.items()}          # (T, N)
    np.savez_compressed(os.path.join(ROOT, "results", f"motifs_{name}.npz"), **R)
    em = info["episode"]
    print(f"{name}: drift {em['drift_total'].mean():.3f} path {em['path_rms'].mean():.3f} yaw dev {em['yaw_dev_rms_deg'].mean():.1f} probing {em['frac_probing'].mean():.2f}")

# ------------------------------------------------------------------ summaries
A = np.degrees(R["A"]); T, _ = A.shape
def binned(x, y, edges):
    m, lo, hi, cnt = [], [], [], []
    for a_, b_ in zip(edges[:-1], edges[1:]):
        sel = (x >= a_) & (x < b_)
        v = y[sel]
        if len(v) < 20:
            m.append(np.nan); lo.append(np.nan); hi.append(np.nan); cnt.append(len(v)); continue
        rng = np.random.default_rng(0)
        bs = np.array([rng.choice(v, len(v)).mean() for _ in range(500)])
        m.append(v.mean()); lo.append(np.percentile(bs, 2.5)); hi.append(np.percentile(bs, 97.5)); cnt.append(len(v))
    return np.array(m), np.array(lo), np.array(hi), np.array(cnt)

valid = R["in_drop"] < 0.5
e_haz = np.array([0, 0.05, 0.2, 0.4, 0.6, 0.8, 1.01])
m_h, lo_h, hi_h, n_h = binned(R["haz"][valid], A[valid], e_haz)
e_turn = np.array([0, 1, 2, 3, 5, 8, 12, 20])
m_t, lo_t, hi_t, n_t = binned(R["d_turn"][valid], A[valid], e_turn)
e_since = np.array([0, 1, 2, 4, 8, 16, 60])
m_s, lo_s, hi_s, n_s = binned(R["t_since"][valid], A[valid], e_since)
e_pw = np.quantile(R["sPw"][valid], [0, 0.2, 0.4, 0.6, 0.8, 1.0])
m_p, lo_p, hi_p, n_p = binned(R["sPw"][valid], A[valid], e_pw)
# event-triggered average around dropout onsets (decision steps of 0.5 s)
lags = np.arange(-12, 9)
eta = np.full(len(lags), np.nan); eta_n = np.zeros(len(lags))
starts = np.argwhere(R["drop_start"])
for li, lag in enumerate(lags):
    vals = []
    for t, n_ in starts:
        tt = t + lag
        if 0 <= tt < T:
            vals.append(A[tt, n_])
    if vals:
        eta[li] = np.mean(vals); eta_n[li] = len(vals)
summary = dict(name=name, haz_edges=e_haz.tolist(), A_vs_haz=m_h.tolist(), turn_edges=e_turn.tolist(), A_vs_turn=m_t.tolist(),
               since_edges=e_since.tolist(), A_vs_since=m_s.tolist(), pw_edges=e_pw.tolist(), A_vs_pw=m_p.tolist(),
               eta_lags_s=(lags * 0.5).tolist(), eta=eta.tolist(), n_onsets=int(len(starts)),
               mean_A_deg=float(A[valid].mean()), frac_probing=float((A[valid] > 5).mean()))
json.dump(summary, open(os.path.join(ROOT, "results", f"motifs_{name}.json"), "w"), indent=1)
print(json.dumps({k: (np.round(v, 2).tolist() if isinstance(v, list) else v) for k, v in summary.items() if k in ["A_vs_haz", "A_vs_turn", "A_vs_since", "A_vs_pw", "eta", "mean_A_deg"]}))

# ------------------------------------------------------------------ figure
ps.setup()
fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.3))
def step_plot(ax, edges, m, lo, hi, col, xlabel, log=False):
    c = 0.5 * (edges[:-1] + edges[1:])
    ax.plot(c, m, "o-", color=col, ms=4, mec="white", mew=0.5)
    ax.fill_between(c, lo, hi, color=col, alpha=0.18, lw=0)
    ax.set_xlabel(xlabel)
    if log:
        ax.set_xscale("log")
col = ps.METHOD["rl"] if is_agent else ps.METHOD["analytic"]
step_plot(axes[0], e_haz, m_h, lo_h, hi_h, col, "dropout hazard from flow quality")
step_plot(axes[1], e_turn, m_t, lo_t, hi_t, col, "distance to next turn (m)")
step_plot(axes[2], e_pw, m_p, lo_p, hi_p, col, "wind uncertainty, filter std (m/s)")
axes[3].plot(lags * 0.5, eta, "o-", color=col, ms=3.5, mec="white", mew=0.5, label="learned residual policy" if is_agent else "rule")
top = np.nanmax(eta)
if is_agent:   # the base rule's suggestion on the same states, for comparison
    Ar = np.degrees(R["rule_A"])
    eta_r = np.full(len(lags), np.nan)
    for li, lag in enumerate(lags):
        v = [Ar[t + lag, n_] for t, n_ in starts if 0 <= t + lag < T]
        if v:
            eta_r[li] = np.mean(v)
    axes[3].plot(lags * 0.5, eta_r, "--", color=ps.INK2, lw=1.1, label="its base rule, same states")
    top = max(top, np.nanmax(eta_r))
axes[3].axvline(0, color=ps.INK3, lw=0.8, ls="--")
axes[3].set_xlabel("time relative to dropout onset (s)")
ylim_top = 10 * np.ceil(1.08 * max(60, top, np.nanmax(m_h) if np.isfinite(m_h).any() else 0) / 10)
for ax in axes:
    ax.set_ylim(0, ylim_top)
for ax in axes[1:]:
    ax.set_yticklabels([])
axes[0].set_ylabel("commanded dither amplitude (deg)")
if is_agent:
    ps.bottom_legend(fig, fontsize=6.8)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
else:
    fig.tight_layout()
ps.save(fig, f"motifs_{name}", FIG)
print("saved motifs figure")
