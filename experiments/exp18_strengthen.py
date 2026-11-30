"""Strengthening runs after the pre-registered optimal-carousel test (exploratory; not pre-registered).
Groups (position-state filter throughout):
  repro     the reciprocating turn on seeds 777-778, re-run on the current code; must reproduce c17_main_recip exactly
            (the only change is an optional sweep span whose default is a full turn)
  rob       robustness of the theory-derived carousels at the ends of the plausible ranges of the unmeasured
            constants (sigma 0.3 / 0.8 m/s^2, k 0.12-0.18 / 0.45-0.60 1/s), seeds 777-778:
            never, dither (selected 90 deg), spin, recip, recip_bal
  bal       the leakage-free reciprocating turn (sweep +-161 deg instead of +-180 deg, which nulls the mean heading phasor
            left by the acceleration-limited reversals), seeds 777-778 / 779-780 / 781-782 and the shoreline
Writes results/eval/c18_<group>_<...>.json. Lock: results/exp18.lock.
Usage: python -u experiments/exp18_strengthen.py <group|all> [n_workers]
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from multiprocessing import Pool

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
LOCK = os.path.join(ROOT, "results", "exp18.lock")
ROB = {"sig0.3": dict(sigma=0.3), "sig0.8": dict(sigma=0.8), "klo": dict(k_range=(0.12, 0.18)), "khi": dict(k_range=(0.45, 0.60))}
SPAN_BAL = 161.0
SEEDS = {"main": [777, 778], "fresh": [779, 780], "confirm": [781, 782]}


def make(pol):
    from probe.baselines import Never, DropoutDither, ShapedCarousel
    if pol == "never":
        return Never()
    if pol == "dither":
        A = json.load(open(os.path.join(ROOT, "results", "recover", "tune2.json")))["best"]["pos_dropdither_A"]["A"]
        return DropoutDither(A)
    if pol == "recip_bal":
        return ShapedCarousel("recip", span_deg=SPAN_BAL)
    return ShapedCarousel(pol)


def tasks(group):
    T = []
    if group in ("repro", "all"):
        T.append(dict(name="c18_repro_recip", pol="recip", seeds=[777, 778]))
    if group in ("rob", "all"):
        for r in ROB:
            for p in ("never", "dither", "spin", "recip", "recip_bal"):
                T.append(dict(name=f"c18_rob_{r}_{p}", pol=p, seeds=[777, 778], rob=r))
    if group in ("bal", "all"):
        for g, sd in SEEDS.items():
            T.append(dict(name=f"c18_bal_{g}", pol="recip_bal", seeds=sd))
        T.append(dict(name="c18_bal_shore", pol="recip_bal", seeds=[777, 778], env="shoreline"))
    return T


def run(task):
    import probe.sim as S
    from probe.params import SensorParams
    rob = ROB.get(task.get("rob"), {})
    if "sigma" in rob:
        sig = rob["sigma"]
        S.SensorParams = lambda: SensorParams(acc_noise=sig)     # fresh process per task (maxtasksperchild=1)
    import experiments.eval_policies as ev
    env_kwargs = dict(estimator="ukf_pos")
    if "k_range" in rob:
        env_kwargs["k_range"] = rob["k_range"]
    if "env" in task:
        env_kwargs["environment"] = task["env"]
    t0 = time.time()
    ev.evaluate(task["name"], make(task["pol"]), env_kwargs=env_kwargs, seeds=task["seeds"])
    p = os.path.join(ROOT, "results", "eval", task["name"] + ".json")
    d = json.load(open(p))
    d["setting"] = dict(estimator="ukf_pos", policy=task["pol"], rob={k: (list(v) if isinstance(v, tuple) else v) for k, v in rob.items()},
                        env=task.get("env"), span_bal=SPAN_BAL if task["pol"] == "recip_bal" else None)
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
    group = sys.argv[1] if len(sys.argv) > 1 else "all"
    if os.path.exists(LOCK):
        raise SystemExit(f"lock held by PID {open(LOCK).read().strip()} ({LOCK}); remove it only if that process is gone")
    open(LOCK, "w").write(str(os.getpid()))
    try:
        import experiments.eval_policies as ev
        code = ev.code_hash()
        todo = [t for t in tasks(group) if not done(t["name"], code)]
        print(f"code {code}: {len(todo)} tasks in group {group}", flush=True)
        nw = int(sys.argv[2]) if len(sys.argv) > 2 else 8
        with Pool(nw, maxtasksperchild=1) as p:
            for name, dt in p.imap_unordered(run, todo):
                print(f"done {name} in {dt:.0f}s", flush=True)
        print("ALL DONE", flush=True)
    finally:
        os.remove(LOCK)
