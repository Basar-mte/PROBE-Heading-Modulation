"""Theory check: the carouselling law puts the best sinusoidal amplitude at the first zero of J0 (138 deg),
beyond the 120 deg bound of the action space used for the selection. Scores a 138 deg dropout-only dither on
the same training flights and objective as tune_dropdither.py, with the amplitude bound relaxed (A_max=2.45 rad,
an environment keyword; the simulator code is unchanged). Writes results/dropdither_j0_train.json."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from probe.env import ProbeEnv
from probe.baselines import DropoutDither
from probe.rl.sac import run_episode

rets, drifts, yaws = [], [], []
for sd in [9000, 9001]:
    env = ProbeEnv(48, seed=sd, rule=DropoutDither(138.0), action_mode="rule", A_max=2.45)
    ret, cost, em = run_episode(env, lambda o: np.zeros((48, 3)))
    rets.append(ret); drifts.append(em["drift_total"]); yaws.append(em["yaw_dev_rms_deg"])
out = dict(A=138.0, loss=float(-np.mean(np.concatenate(rets))), drift=float(np.mean(np.concatenate(drifts))),
           heading=float(np.mean(np.concatenate(yaws))))
json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "results", "dropdither_j0_train.json"), "w"), indent=1)
print(out)
