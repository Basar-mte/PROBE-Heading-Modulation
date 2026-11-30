"""Low-dimensional policy search (CMA-ES) for the reference-aware rule on a FIXED set of training
scenarios (common random numbers, as in PEGASUS): every candidate is scored on the same flights.
Training scenarios use env seeds 9000+, disjoint from the evaluation seeds (777, 778).
Objective: mean episode return of the task (price of looking + path error), the same reward the
learned policies maximise. Parameters: log mu, logit h0, log sigma_e scale, log T_d.
Writes results/tune_rule.json (run: python -u experiments/tune_rule.py).
PROBE_TUNE_EST=ukf_pos tunes with the position-state filter (writes *_pos.json).
PROBE_TUNE_RULE=carousel tunes the carouselling two-role rule instead (log mu, logit h0, log T_c, log T_d),
starting from the tuned reference-aware values, and writes results/tune_carousel.json."""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool

RULE = os.environ.get("PROBE_TUNE_RULE", "refaware")
EST = os.environ.get("PROBE_TUNE_EST", "ukf")          # ukf_pos: filter with position states (PosWindUKF)
_sfx = "_pos" if EST == "ukf_pos" else ""
OUT = os.path.join(os.path.dirname(__file__), "..", "results", ("tune_rule" if RULE == "refaware" else f"tune_{RULE}") + _sfx + ".json")
N_ENV = int(os.environ.get("PROBE_TUNE_N", "48"))
SEEDS = [9000, 9001]


def decode(x):
    if RULE == "carousel":
        return dict(mu=float(np.exp(x[0])), h0=float(1 / (1 + np.exp(-x[1]))), T_c=float(np.exp(x[2])), T_d=float(np.exp(x[3])))
    return dict(mu=float(np.exp(x[0])), h0=float(1 / (1 + np.exp(-x[1]))), sigma_e=float(0.085 * np.exp(x[2])), T_d=float(np.exp(x[3])))


def make_rule(p):
    if RULE == "carousel":
        from probe.tworole import CarouselTwoRoleRule
        return CarouselTwoRoleRule(**p)
    from probe.tworole import ReferenceAwareRule
    return ReferenceAwareRule(**p)


def score(x):
    from probe.env import ProbeEnv
    from probe.rl.sac import run_episode
    p = decode(x)
    rets, drifts, yaws = [], [], []
    for sd in SEEDS:
        env = ProbeEnv(N_ENV, seed=sd, rule=make_rule(p), action_mode="rule", estimator=EST)
        ret, cost, em = run_episode(env, lambda o: np.zeros((N_ENV, 3)))
        rets.append(ret); drifts.append(em["drift_total"]); yaws.append(em["yaw_dev_rms_deg"])
    return float(-np.mean(np.concatenate(rets))), float(np.mean(np.concatenate(drifts))), float(np.mean(np.concatenate(yaws)))


if __name__ == "__main__":
    import cma
    if RULE == "carousel":
        x0 = [np.log(80.0), np.log(0.013 / 0.987), np.log(4.0), np.log(1.9)]
        es = cma.CMAEvolutionStrategy(x0, 0.5, {"popsize": 8, "maxiter": int(os.environ.get("PROBE_TUNE_ITERS", "10")), "seed": 1, "verbose": -9})
    else:
        x0 = [np.log(30.0), np.log(0.05 / 0.95), 0.0, np.log(2.0)]
        es = cma.CMAEvolutionStrategy(x0, 0.6, {"popsize": 8, "maxiter": 12, "seed": 1, "verbose": -9})
    log = []
    t0 = time.time()
    with Pool(int(os.environ.get("PROBE_POOL", "8"))) as pool:
        base = pool.map(score, [x0])[0]
        print(f"start {decode(x0)}: loss {base[0]:.2f} drift {base[1]:.3f} heading {base[2]:.1f}", flush=True)
        while not es.stop():
            X = es.ask()
            out = pool.map(score, X)
            es.tell(X, [o[0] for o in out])
            i = int(np.argmin([o[0] for o in out]))
            log.append(dict(gen=len(log), best=decode(X[i]), loss=out[i][0], drift=out[i][1], heading=out[i][2],
                            mean_loss=float(np.mean([o[0] for o in out]))))
            print(f"gen {len(log):2d}: best loss {out[i][0]:.2f} drift {out[i][1]:.3f} heading {out[i][2]:.1f}  {decode(X[i])}  [{time.time() - t0:.0f}s]", flush=True)
            json.dump(dict(start=dict(params=decode(x0), loss=base[0], drift=base[1], heading=base[2]), log=log,
                           xbest=list(map(float, es.result.xbest)), best=decode(es.result.xbest)), open(OUT, "w"), indent=1)
    print("best", decode(es.result.xbest), "loss", es.result.fbest)
