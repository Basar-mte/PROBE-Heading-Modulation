"""Component ablations of the two-role rule, a continuous-carouselling baseline, and robustness of the
policy-level result to the two unmeasured constants (accelerometer noise sigma, drag coefficient k).

All runs use the held-out evaluation episodes of eval_policies.py (seeds 777, 778; 2 x 96 episodes), so
every result pairs with results/eval/never.json and the other mixed-domain files. The two-role rule keeps
the parameters selected on training flights (results/tune_carousel.json); nothing is re-tuned here.

Ablations (2 x 3 factorial on the two roles, plus turn awareness):
  information role  on / off      x   carouselling role  adaptive / fixed 120 deg / off
  existing files cover: on+adaptive (tworole_tuned), off+fixed (dropdither_tuned), off+off (never).
Robustness: sigma in {0.3, 0.8} m/s^2 at nominal k; k in {0.12-0.18, 0.45-0.60} 1/s at nominal sigma;
policies never, diagonal rule mu=30, dropout-only dither 120 deg, two-role rule.

Usage: python -u experiments/exp10_ablations.py [n_workers]
A PID lock (results/exp10.lock) prevents a second driver; finished files with the current code
fingerprint are skipped, so the driver can be re-run after an interruption.
"""
import os, sys, json, time
from multiprocessing import Pool

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
LOCK = os.path.join(ROOT, "results", "exp10.lock")
A120_OM = None  # filled in worker (fastest feasible frequency for 120 deg, as DropoutDither uses)


def _variants():
    import numpy as np
    from probe.tworole import CarouselTwoRoleRule

    class NoInfo(CarouselTwoRoleRule):
        """Information role off: never probe while the flow is valid; adaptive carouselling in dropouts."""
        name = "tworole_noinfo"

        def __call__(self, env):
            A, om, dv = super().__call__(env)
            valid = env.last_out["flow_valid"]
            return np.where(valid, 0.0, A), om, np.where(valid, 0.0, dv)

    class FixedA(CarouselTwoRoleRule):
        """Carouselling amplitude fixed at 120 deg instead of chosen from the body-fixed error variance."""
        name = "tworole_fixedA"

        def __call__(self, env):
            A, om, dv = super().__call__(env)
            valid = env.last_out["flow_valid"]
            Ad = np.radians(120.0)
            om_d = min(np.pi, env.yaw_rate_cap / Ad, np.sqrt(env.yaw_acc_cap / Ad))
            om_d = float(np.clip(om_d, env.om_min, env.om_max))
            return np.where(valid, A, Ad), np.where(valid, om, om_d), dv

    class NoCarousel(CarouselTwoRoleRule):
        """Carouselling role off: no dither in dropouts, and no carouselling term in the probe's value."""
        name = "tworole_nocar"

        def carousel_cost(self, s2, c_h):
            return np.zeros(np.shape(s2)), np.zeros(np.shape(s2), dtype=int)   # Ad[0] = 0

    class NoTurn(CarouselTwoRoleRule):
        """Turn-blind information role: the next heading change is taken as zero (no wind-bias split value)."""
        name = "tworole_noturn"

        def __call__(self, env):
            orig = env.next_turn_angle
            env.next_turn_angle = lambda: np.zeros(env.N)
            try:
                return super().__call__(env)
            finally:
                env.next_turn_angle = orig

    return dict(noinfo=NoInfo, fixedA=FixedA, nocar=NoCarousel, noturn=NoTurn)


def tasks():
    out = []
    for v in ["noinfo", "fixedA", "nocar", "noturn"]:
        out.append(dict(name=f"abl_tworole_{v}", policy=("variant", v), setting=None))
    out.append(dict(name="always_A120", policy=("always120", None), setting=None))
    settings = [("sig0.3", dict(acc_noise=0.3)), ("sig0.8", dict(acc_noise=0.8)),
                ("klo", dict(k_range=(0.12, 0.18))), ("khi", dict(k_range=(0.45, 0.60)))]
    for tag, st in settings:
        for pol in ["never", "analytic30", "dropdither", "tworole"]:
            out.append(dict(name=f"rob_{tag}_{pol}", policy=(pol, None), setting=st))
    return out


def run(task):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import numpy as np
    import probe.sim as S
    from probe.params import SensorParams
    st = task["setting"] or {}
    if "acc_noise" in st:
        sig = st["acc_noise"]
        S.SensorParams = lambda: SensorParams(acc_noise=sig)     # fresh process per task (maxtasksperchild=1)
    import experiments.eval_policies as ev
    from probe.baselines import Never, Always, AnalyticRule, DropoutDither
    from probe.tworole import CarouselTwoRoleRule
    best = json.load(open(os.path.join(ROOT, "results", "tune_carousel.json")))["best"]
    best_A = json.load(open(os.path.join(ROOT, "results", "tune_dropdither.json")))["best_A"]
    kind, arg = task["policy"]
    if kind == "variant":
        pol = _variants()[arg](**best)
    elif kind == "always120":
        Ad = np.radians(120.0)
        om = min(np.pi, 4.0 / Ad, np.sqrt(20.0 / Ad))
        pol = Always(A_deg=120.0, f=om / (2 * np.pi))
    elif kind == "never":
        pol = Never()
    elif kind == "analytic30":
        pol = AnalyticRule(lam=30)
    elif kind == "dropdither":
        pol = DropoutDither(best_A)
    elif kind == "tworole":
        pol = CarouselTwoRoleRule(**best)
    env_kwargs = {}
    if "k_range" in st:
        env_kwargs["k_range"] = st["k_range"]
    t0 = time.time()
    out = ev.evaluate(task["name"], pol, env_kwargs=env_kwargs or None)
    out_path = os.path.join(ROOT, "results", "eval", task["name"] + ".json")
    d = json.load(open(out_path))
    d["setting"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in st.items()}
    json.dump(d, open(out_path, "w"))
    return task["name"], time.time() - t0


def done(name, code):
    p = os.path.join(ROOT, "results", "eval", name + ".json")
    if not os.path.exists(p):
        return False
    try:
        return json.load(open(p)).get("code") == code
    except Exception:
        return False


if __name__ == "__main__":
    if os.path.exists(LOCK):
        pid = open(LOCK).read().strip()
        raise SystemExit(f"lock held by PID {pid} ({LOCK}); remove it only if that process is gone")
    open(LOCK, "w").write(str(os.getpid()))
    try:
        import experiments.eval_policies as ev
        code = ev.code_hash()
        todo = [t for t in tasks() if not done(t["name"], code)]
        print(f"code {code}: {len(todo)} tasks to run", flush=True)
        nw = int(sys.argv[1]) if len(sys.argv) > 1 else 7
        with Pool(nw, maxtasksperchild=1) as p:
            for name, dt in p.imap_unordered(run, todo):
                print(f"done {name} in {dt:.0f}s", flush=True)
        print("ALL DONE", flush=True)
    finally:
        os.remove(LOCK)
