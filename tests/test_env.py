"""WP4 smoke test: environment with fixed policies (run: python tests/test_env.py)."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from probe.env import ProbeEnv, OBS_NAMES
from probe.baselines import Never, Always, Threshold, AnalyticRule
from probe.rl.sac import run_episode


def evaluate(policy, N=16, seed=5, label=""):
    env = ProbeEnv(N, seed=seed, rule=policy, action_mode="rule")
    t0 = time.time()
    ret, cost, em = run_episode(env, lambda o: np.zeros((N, 3)))
    el = time.time() - t0
    print(f"--- {label:28s} wall {el:5.1f}s ({el / env.n_steps / N * 1e3:.1f} ms per env-decision)")
    print(f"    return {ret.mean():7.2f}  drift {em['drift_total'].mean():.3f} m  n_drop {em['n_drop'].mean():.2f}  drop_time {em['drop_time'].mean():.1f}s"
          f"  path RMS {em['path_rms'].mean():.3f}  yaw dev {em['yaw_dev_rms_deg'].mean():5.1f} deg  dv {em['dv_rms'].mean():.3f}"
          f"  w err {em['w_err_mean'].mean():.3f}  dir err {em['dir_err_rms_deg'].mean():.1f}  probing {em['frac_probing'].mean():.2f}")
    return env, em


if __name__ == "__main__":
    env, _ = evaluate(Never(), label="never")
    obs = env.reset()
    print("obs dim", obs.shape, "first row:", dict(zip(OBS_NAMES, np.round(obs[0], 3))))
    evaluate(Always(A_deg=45, f=0.5), label="always 45deg 0.5Hz")
    evaluate(Always(A_deg=90, f=0.4), label="always 90deg 0.4Hz")
    evaluate(Threshold(theta=0.3, A_deg=45), label="threshold 0.3")
    for lam in [0.3, 1.0, 3.0]:
        evaluate(AnalyticRule(lam=lam), label=f"analytic lam={lam}")
