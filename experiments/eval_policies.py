"""Evaluate probe policies on a common, paired set of evaluation episodes.

Each policy is run on the same wind / floor / path draws (same env seed), so
differences are paired. Writes results/eval/<name>.json with per-episode
metrics and the mean with bootstrap 95% CI.

Usage
  python -u experiments/eval_policies.py baselines            # never/always/threshold/analytic sweeps
  python -u experiments/eval_policies.py agent <tag> [tags..] # trained agents (results/rl/<tag>/agent.pt)
  python -u experiments/eval_policies.py inertial             # inertial-only baseline (no drag model)
  python -u experiments/eval_policies.py sweep_k              # sensitivity of never/analytic to k and acc noise
"""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from probe.env import ProbeEnv
from probe.baselines import Never, Always, Threshold, AnalyticRule
from probe.rl.sac import SACLag, run_episode

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "eval")
os.makedirs(OUT, exist_ok=True)
N_EVAL = int(os.environ.get("PROBE_N_EVAL", "96"))
N_REP = int(os.environ.get("PROBE_N_REP", "2"))      # repeats with different seeds -> N_EVAL * N_REP episodes
BASE_SEED = 777


def ci(x):
    x = np.asarray(x, float)
    rng = np.random.default_rng(0)
    m = x.mean()
    bs = np.array([rng.choice(x, len(x)).mean() for _ in range(1000)])
    return float(m), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def code_hash():
    """Fingerprint of the simulation core (simulator, sensors, estimator, environment, controller)."""
    import hashlib, glob as _g
    h = hashlib.sha256()
    pdir = os.path.join(os.path.dirname(__file__), "..", "probe")
    files = sorted(_g.glob(os.path.join(pdir, "*.py")) + _g.glob(os.path.join(pdir, "rl", "*.py")))
    for f in files:
        # simulation core only: policy code (baselines, two-role rule, RL) does not affect pairing
        if os.path.basename(f) in ("plotstyle.py", "mujoco_render.py", "textures.py", "stats.py", "baselines.py",
                                   "tworole.py", "sac.py", "__init__.py"):
            continue
        h.update(open(f, "rb").read())
    return h.hexdigest()[:12]


def evaluate(name, policy=None, agent=None, action_mode="rule", obs_mode="full", env_kwargs=None, seeds=None):
    seeds = seeds or [BASE_SEED + i for i in range(N_REP)]
    rows = {}
    t0 = time.time()
    for sd in seeds:
        env = ProbeEnv(N_EVAL, seed=sd, rule=policy, action_mode=action_mode, obs_mode=obs_mode, **(env_kwargs or {}))
        if agent is not None:
            pol = lambda o: agent.act(o, deterministic=True)
        else:
            pol = lambda o: np.zeros((env.N, 3))
        ret, cost, em = run_episode(env, pol)
        em = dict(em)
        em["ret"] = ret
        em["cost"] = cost
        em["seed"] = np.full(env.N, sd)
        for k_, v_ in em.items():
            rows.setdefault(k_, []).append(np.asarray(v_))
    rows = {k_: np.concatenate(v_) for k_, v_ in rows.items()}
    summ = {k_: ci(v_) for k_, v_ in rows.items() if v_.ndim == 1 and k_ != "seed"}
    out = dict(name=name, n=int(len(rows["ret"])), code=code_hash(), n_eval=N_EVAL, seeds=seeds, summary=summ,
               per_episode={k_: v_.tolist() for k_, v_ in rows.items()})
    json.dump(out, open(os.path.join(OUT, name + ".json"), "w"))
    s = summ
    print(f"{name:30s} n={out['n']}  ret {s['ret'][0]:8.2f}  yaw dev {s['yaw_dev_rms_deg'][0]:5.1f} deg  probe cost {s['probe_cost'][0]:.3f}"
          f"  drift {s['drift_total'][0]:.3f} [{s['drift_total'][1]:.3f},{s['drift_total'][2]:.3f}] m  path RMS {s['path_rms'][0]:.3f}"
          f"  w err {s['w_err_mean'][0]:.3f}  probing {s['frac_probing'][0]:.2f}  n_drop {s['n_drop'][0]:.2f}  [{time.time() - t0:.0f}s]", flush=True)
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "baselines"
    if what == "baselines":
        evaluate("never", Never())
        for A in [20, 45, 90]:
            evaluate(f"always_A{A}", Always(A_deg=A, f=0.5 if A < 90 else 0.4))
        for th in [0.2, 0.35, 0.5, 0.8]:
            evaluate(f"threshold_{th}", Threshold(theta=th, A_deg=45))
        for lam in [3, 10, 30, 100, 300]:
            evaluate(f"analytic_lam{lam}", AnalyticRule(lam=lam))
    elif what == "inertial":
        evaluate("inertial_never", Never(), env_kwargs=dict(estimator="inertial"))
    elif what == "baselines_full":
        from probe.baselines import AnalyticRuleFull
        for lam in [30, 100]:
            evaluate(f"analyticfull_lam{lam}", AnalyticRuleFull(lam=lam, flow_aware=True))
        evaluate("analytic_fa_lam30", AnalyticRule(lam=30, flow_aware=True))
    elif what == "envs_full":
        from probe.baselines import AnalyticRuleFull
        from probe.environments import ENVIRONMENTS
        for env_name in (sys.argv[2:] or list(ENVIRONMENTS)):
            evaluate(f"env_{env_name}_analyticfull30", AnalyticRuleFull(lam=30, flow_aware=True), env_kwargs=dict(environment=env_name))
    elif what == "agent":
        for tag in sys.argv[2:]:
            d = os.path.join(os.path.dirname(__file__), "..", "results", "rl", tag)
            if not os.path.exists(os.path.join(d, "agent.pt")):
                print(f"skip {tag}: no checkpoint", flush=True)
                continue
            args = json.load(open(os.path.join(d, "args.json")))
            if args["mode"] == "residual_refaware":
                from probe.tworole import ReferenceAwareRule
                rule, amode = ReferenceAwareRule(**args["rule_params"]), "residual"
            else:
                rule, amode = (AnalyticRule(lam=args["rule_lam"]) if args["mode"] == "residual" else None), args["mode"]
            env0 = ProbeEnv(2, seed=0, rule=rule, action_mode=amode, obs_mode=args["obs"])
            agent = SACLag(env0.obs_dim, env0.act_dim, hidden=args["hidden"])
            agent.load(os.path.join(d, "agent.pt"))
            evaluate(f"agent_{tag}", rule, agent=agent, action_mode=amode, obs_mode=args["obs"],
                     env_kwargs=dict(weights=dict(c_t=args.get("c_t", 1.0))))
    elif what == "envs":
        from probe.environments import ENVIRONMENTS
        for env_name in (sys.argv[2:] or list(ENVIRONMENTS)):
            for name, pol in [("never", Never()), ("always45", Always(A_deg=45, f=0.5)),
                              ("analytic30", AnalyticRule(lam=30)), ("analytic100", AnalyticRule(lam=100))]:
                evaluate(f"env_{env_name}_{name}", pol, env_kwargs=dict(environment=env_name))
    elif what == "agent_envs":
        from probe.environments import ENVIRONMENTS
        tag = sys.argv[2]
        d = os.path.join(os.path.dirname(__file__), "..", "results", "rl", tag)
        args = json.load(open(os.path.join(d, "args.json")))
        if args["mode"] == "residual_refaware":
            from probe.tworole import ReferenceAwareRule
            rule, amode = ReferenceAwareRule(**args["rule_params"]), "residual"
        else:
            rule, amode = (AnalyticRule(lam=args["rule_lam"]) if args["mode"] == "residual" else None), args["mode"]
        env0 = ProbeEnv(2, seed=0, rule=rule, action_mode=amode, obs_mode=args["obs"])
        agent = SACLag(env0.obs_dim, env0.act_dim, hidden=args["hidden"])
        agent.load(os.path.join(d, "agent.pt"))
        for env_name in (sys.argv[3:] or list(ENVIRONMENTS)):
            evaluate(f"env_{env_name}_agent_{tag}", rule, agent=agent, action_mode=amode, obs_mode=args["obs"],
                     env_kwargs=dict(environment=env_name, weights=dict(c_t=args.get("c_t", 1.0))))
    elif what == "sweep_k":
        for k_ in [0.15, 0.3, 0.5]:
            for name, pol in [("never", Never()), ("analytic30", AnalyticRule(lam=30))]:
                evaluate(f"sweepk_{k_}_{name}", pol, env_kwargs=dict(k_range=(k_, k_ + 1e-6)))
    else:
        raise SystemExit("unknown mode")
