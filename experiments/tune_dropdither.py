"""Choose the amplitude of the dropout-only dither control on the training scenarios (env seeds 9000, 9001,
48 flights each), with the objective used to tune the rules (minus the mean task return), so that the control
gets the same selection budget as the tuned rules. Writes results/tune_dropdither.json."""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "tune_dropdither.json")
N_ENV, SEEDS = 48, [9000, 9001]
AMPS = [60.0, 75.0, 90.0, 105.0, 120.0]


def score(A):
    from probe.env import ProbeEnv
    from probe.baselines import DropoutDither
    from probe.rl.sac import run_episode
    rets, drifts, yaws = [], [], []
    for sd in SEEDS:
        env = ProbeEnv(N_ENV, seed=sd, rule=DropoutDither(A), action_mode="rule")
        ret, cost, em = run_episode(env, lambda o: np.zeros((N_ENV, 3)))
        rets.append(ret); drifts.append(em["drift_total"]); yaws.append(em["yaw_dev_rms_deg"])
    return dict(A=A, loss=float(-np.mean(np.concatenate(rets))), drift=float(np.mean(np.concatenate(drifts))),
                heading=float(np.mean(np.concatenate(yaws))))


if __name__ == "__main__":
    t0 = time.time()
    with Pool(int(os.environ.get("PROBE_POOL", "3"))) as pool:
        rows = pool.map(score, AMPS)
    for r in rows:
        print(f"A {r['A']:5.0f}: loss {r['loss']:.2f} drift {r['drift']:.3f} heading {r['heading']:.1f}", flush=True)
    best = min(rows, key=lambda r: r["loss"])
    json.dump(dict(rows=rows, best_A=best["A"]), open(OUT, "w"), indent=1)
    print("best A", best["A"], f"[{time.time() - t0:.0f}s]")
