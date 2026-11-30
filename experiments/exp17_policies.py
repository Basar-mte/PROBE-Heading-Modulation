"""The optimal carousel in flight: the theory-derived carousels against never probing and the selected dropout dither.

Pre-registered in results/prereg_carousel.md (written before any of these flights was simulated). All policies use
the position-state filter. No parameter of the new carousels is tuned: both run at the vehicle's yaw-rate cap.
  never        no probing (outage correction only)
  dither       dropout dither at the amplitude selected on training flights (90 deg)
  spin         uniform yaw rotation at 4 rad/s during every dropout (optimal balanced carousel, Theorem 1)
  recip        reciprocating full turns at 4 rad/s (balanced, bounded net rotation)
Groups:
  main / fresh / confirm   seeds 777-778 / 779-780 / 781-782 (2 x 96 each), mixed domain
  scale                    seeds 777-778 with a gyro scale-factor error of 0.5 % (1 sigma per axis); every other
                           random draw is identical to group main, so the two are paired flight by flight
  shore                    shoreline environment (long dropouts over water), seeds 777-778
Writes results/eval/c17_<group>_<policy>.json. Lock: results/exp17.lock.
Usage: python -u experiments/exp17_policies.py <group|all> [n_workers]
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from multiprocessing import Pool

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
LOCK = os.path.join(ROOT, "results", "exp17.lock")
SEEDS = {"main": [777, 778], "fresh": [779, 780], "confirm": [781, 782], "scale": [777, 778], "shore": [777, 778]}
POLS = ["never", "dither", "spin", "recip"]
GYRO_SCALE = 0.005


def make(pol):
    from probe.baselines import Never, DropoutDither, ShapedCarousel
    if pol == "never":
        return Never()
    if pol == "dither":
        A = json.load(open(os.path.join(ROOT, "results", "recover", "tune2.json")))["best"]["pos_dropdither_A"]["A"]
        return DropoutDither(A)
    return ShapedCarousel(pol)


def tasks(group):
    groups = list(SEEDS) if group == "all" else [group]
    return [dict(name=f"c17_{g}_{p}", group=g, pol=p) for g in groups for p in POLS]


def run(task):
    import probe.sim as S
    from probe.params import SensorParams
    if task["group"] == "scale":
        S.SensorParams = lambda: SensorParams(gyro_scale=GYRO_SCALE)    # fresh process per task (maxtasksperchild=1)
    import experiments.eval_policies as ev
    env_kwargs = dict(estimator="ukf_pos")
    if task["group"] == "shore":
        env_kwargs["environment"] = "shoreline"
    t0 = time.time()
    ev.evaluate(task["name"], make(task["pol"]), env_kwargs=env_kwargs, seeds=SEEDS[task["group"]])
    p = os.path.join(ROOT, "results", "eval", task["name"] + ".json")
    d = json.load(open(p))
    d["setting"] = dict(estimator="ukf_pos", policy=task["pol"], group=task["group"],
                        gyro_scale=GYRO_SCALE if task["group"] == "scale" else 0.0,
                        env="shoreline" if task["group"] == "shore" else None)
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
        nw = int(sys.argv[2]) if len(sys.argv) > 2 else 8
        with Pool(nw, maxtasksperchild=1) as p:
            for name, dt in p.imap_unordered(run, todo):
                print(f"done {name} in {dt:.0f}s", flush=True)
        print("ALL DONE", flush=True)
    finally:
        os.remove(LOCK)
