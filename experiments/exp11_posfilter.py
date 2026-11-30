"""Re-evaluation with the position-state filter (PosWindUKF) as the baseline estimator.

Every policy is flown on the held-out evaluation episodes of eval_policies.py (seeds 777, 778; 2 x 96) with
BOTH filters, so that the estimator effect and the probing effect separate on paired flights:
  original filter (position integrated outside the filter)  -> results/eval/<name>.json   (re-run on the
      current code for the settled-drift metric; drift_total reproduces the earlier files exactly)
  position-state filter                                      -> results/eval/pos_<name>.json
Parameters: the dropout dither, the gated carousels and the two-role rule were selected under the
position-state filter on training flights only (results/recover/tune2.json, results/tune_carousel_pos.json);
the information-only rules keep their earlier selections.

Groups: main (mixed domain), envs (five environments), robust (sigma, k), and the tasks that need the
re-tuned two-role rule (run after experiments/tune_rule.py with PROBE_TUNE_RULE=carousel PROBE_TUNE_EST=ukf_pos).
Usage: python -u experiments/exp11_posfilter.py <group|all> [n_workers]
Lock: results/exp11.lock; finished files with the current code fingerprint are skipped.
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from multiprocessing import Pool

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
LOCK = os.path.join(ROOT, "results", "exp11.lock")
ENVS = ["lab", "warehouse", "forest", "urban", "shoreline"]
ROB = {"sig0.3": dict(sigma=0.3), "sig0.8": dict(sigma=0.8), "klo": dict(k_range=(0.12, 0.18)), "khi": dict(k_range=(0.45, 0.60))}


def sel():
    t2 = json.load(open(os.path.join(ROOT, "results", "recover", "tune2.json")))["best"]
    return dict(A_dd=t2["pos_dropdither_A"]["A"], T_on=t2["pos_tgs_T"]["probe"]["T_on"], theta=t2["pos_rgs_th"]["probe"]["theta"])


def tworole_params(pos):
    f = "tune_carousel_pos.json" if pos else "tune_carousel.json"
    p = os.path.join(ROOT, "results", f)
    return json.load(open(p))["best"] if os.path.exists(p) else None


def make(policy, pos):
    import numpy as np
    from probe.baselines import Never, Always, AnalyticRule, AnalyticRuleFull, DropoutDither, GatedCarousel
    from probe.tworole import CarouselTwoRoleRule, ReferenceAwareRule
    s = sel()
    kind, arg = policy
    if kind == "never":
        return Never()
    if kind == "always":
        Ad = np.radians(arg)
        om = min(np.pi, 4.0 / Ad, np.sqrt(20.0 / Ad)) if arg > 90 else 2 * np.pi * 0.5
        return Always(A_deg=arg, f=om / (2 * np.pi))
    if kind == "analytic":
        return AnalyticRule(lam=arg)
    if kind == "analyticfull":
        return AnalyticRuleFull(lam=arg, flow_aware=True)
    if kind == "refaware":
        return ReferenceAwareRule(**json.load(open(os.path.join(ROOT, "results", "tune_rule.json")))["best"])
    if kind == "dropdither":
        return DropoutDither(s["A_dd"] if arg == "sel" else arg)
    if kind == "gatedT":
        return GatedCarousel(120.0, T_on=s["T_on"])
    if kind == "gatedU":
        return GatedCarousel(120.0, theta=s["theta"])
    if kind == "tworole":
        return CarouselTwoRoleRule(**tworole_params(pos))
    raise ValueError(kind)


MAIN = [("never", ("never", None)), ("always_A45", ("always", 45.0)), ("always_A120", ("always", 120.0)),
        ("analytic_lam30", ("analytic", 30.0)), ("analyticfull_lam30", ("analyticfull", 30.0)),
        ("refaware_tuned", ("refaware", None)), ("dropdither_A120", ("dropdither", 120.0)),
        ("gatedT", ("gatedT", None))]
MAIN_POS_ONLY = [("dropdither_sel", ("dropdither", "sel")), ("gatedU", ("gatedU", None))]


def tasks(group):
    T = []
    if group in ("main", "all"):
        for n, p in MAIN:
            T.append(dict(name=n, policy=p, pos=False))
            T.append(dict(name="pos_" + n, policy=p, pos=True))
        for n, p in MAIN_POS_ONLY:
            T.append(dict(name="pos_" + n, policy=p, pos=True))
    if group in ("envs", "all"):
        for e in ENVS:
            for n, p in [("never", ("never", None)), ("dropdither", ("dropdither", 120.0)), ("gatedT", ("gatedT", None))]:
                T.append(dict(name=f"env_{e}_{n}", policy=p, pos=False, env=e))
                T.append(dict(name=f"env_{e}_pos_{n}", policy=p, pos=True, env=e))
            T.append(dict(name=f"env_{e}_pos_dropdither_sel", policy=("dropdither", "sel"), pos=True, env=e))
    if group in ("robust", "all"):
        for r in ROB:
            for n, p in [("never", ("never", None)), ("dropdither_sel", ("dropdither", "sel")), ("gatedT", ("gatedT", None))]:
                T.append(dict(name=f"rob_{r}_pos_{n}", policy=p, pos=True, rob=r))
    if group in ("tworole", "all") and tworole_params(True) is not None:
        T.append(dict(name="tworole_tuned", policy=("tworole", None), pos=False))
        T.append(dict(name="pos_tworole_tuned", policy=("tworole", None), pos=True))
        for e in ENVS:
            T.append(dict(name=f"env_{e}_tworole", policy=("tworole", None), pos=False, env=e))
            T.append(dict(name=f"env_{e}_pos_tworole", policy=("tworole", None), pos=True, env=e))
        for r in ROB:
            T.append(dict(name=f"rob_{r}_pos_tworole", policy=("tworole", None), pos=True, rob=r))
    if group == "confirm":
        # pre-registered tail-risk test (results/prereg_tail.md) on seeds never used before
        for n, p in [("never", ("never", None)), ("dropdither_sel", ("dropdither", "sel")),
                     ("dropdither_A120", ("dropdither", 120.0)), ("gatedT", ("gatedT", None)), ("tworole", ("tworole", None))]:
            T.append(dict(name="cf_pos_" + n, policy=p, pos=True, seeds=[781, 782]))
        T.append(dict(name="cf_never", policy=("never", None), pos=False, seeds=[781, 782]))
    if group in ("agents", "all"):
        # learned comparators: trained with the original filter, re-evaluated on the current code for the settled metric
        for tag in [f"res_b075_s{s}" for s in range(5)] + [f"v2_s{s}" for s in range(5)]:
            T.append(dict(name=f"agent_{tag}", agent=tag, pos=False))
    return T


def run_agent(task):
    import experiments.eval_policies as ev
    from probe.env import ProbeEnv
    from probe.baselines import AnalyticRule
    from probe.rl.sac import SACLag
    tag = task["agent"]
    d = os.path.join(ROOT, "results", "rl", tag)
    args = json.load(open(os.path.join(d, "args.json")))
    if args["mode"] == "residual_refaware":
        from probe.tworole import ReferenceAwareRule
        rule, amode = ReferenceAwareRule(**args["rule_params"]), "residual"
    else:
        rule, amode = (AnalyticRule(lam=args["rule_lam"]) if args["mode"] == "residual" else None), args["mode"]
    env0 = ProbeEnv(2, seed=0, rule=rule, action_mode=amode, obs_mode=args["obs"])
    agent = SACLag(env0.obs_dim, env0.act_dim, hidden=args["hidden"])
    agent.load(os.path.join(d, "agent.pt"))
    t0 = time.time()
    ev.evaluate(task["name"], rule, agent=agent, action_mode=amode, obs_mode=args["obs"],
                env_kwargs=dict(weights=dict(c_t=args.get("c_t", 1.0))))
    return task["name"], time.time() - t0


def run(task):
    if "agent" in task:
        return run_agent(task)
    import probe.sim as S
    from probe.params import SensorParams
    rob = ROB.get(task.get("rob"), {})
    if "sigma" in rob:
        sig = rob["sigma"]
        S.SensorParams = lambda: SensorParams(acc_noise=sig)     # fresh process per task (maxtasksperchild=1)
    import experiments.eval_policies as ev
    env_kwargs = dict(estimator="ukf_pos" if task["pos"] else "ukf")
    if "env" in task:
        env_kwargs["environment"] = task["env"]
    if "k_range" in rob:
        env_kwargs["k_range"] = rob["k_range"]
    t0 = time.time()
    ev.evaluate(task["name"], make(task["policy"], task["pos"]), env_kwargs=env_kwargs, seeds=task.get("seeds"))
    p = os.path.join(ROOT, "results", "eval", task["name"] + ".json")
    d = json.load(open(p))
    d["setting"] = dict(estimator=env_kwargs["estimator"], policy=list(task["policy"]), env=task.get("env"),
                        rob={k: (list(v) if isinstance(v, tuple) else v) for k, v in rob.items()})
    json.dump(d, open(p, "w"))
    return task["name"], time.time() - t0


def done(name, code):
    p = os.path.join(ROOT, "results", "eval", name + ".json")
    if not os.path.exists(p):
        return False
    try:
        d = json.load(open(p))
        return d.get("code") == code and "drift_settled" in d["per_episode"]
    except Exception:
        return False


if __name__ == "__main__":
    group = sys.argv[1] if len(sys.argv) > 1 else "main"
    if os.path.exists(LOCK):
        raise SystemExit(f"lock held by PID {open(LOCK).read().strip()} ({LOCK}); remove it only if that process is gone")
    open(LOCK, "w").write(str(os.getpid()))
    try:
        import experiments.eval_policies as ev
        code = ev.code_hash()
        todo = [t for t in tasks(group) if not done(t["name"], code)]
        print(f"code {code}: {len(todo)} tasks in group {group}", flush=True)
        nw = int(sys.argv[2]) if len(sys.argv) > 2 else 6
        with Pool(nw, maxtasksperchild=1) as p:
            for name, dt in p.imap_unordered(run, todo):
                print(f"done {name} in {dt:.0f}s", flush=True)
        print("ALL DONE", flush=True)
    finally:
        os.remove(LOCK)
