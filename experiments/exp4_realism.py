"""Sensitivity to two modelling assumptions raised in review:
 (a) the attitude filter is drag-aware with the calibrated k, so the residual drag
     (k_true - k_cal) v_air is absorbed into the tilt like a bias;
 (b) the filter's flow noise is derived from the reported quality, height and gyro
     rather than the true value.
Runs the corridor convergence (passive vs 30 deg dither) and a mixed-domain policy
comparison (never vs analytic rule) under each setting.
Writes results/exp4_realism.json (run: python -u experiments/exp4_realism.py)."""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from probe.params import SensorParams
from probe.sim import Simulation
from probe.env import ProbeEnv
from probe.baselines import Never, AnalyticRule
from probe.rl.sac import run_episode

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "exp4_realism.json")
N_CONV = int(os.environ.get("PROBE_N_CONV", "96"))
N_EVAL = int(os.environ.get("PROBE_N_EVAL", "64"))
settings = {"baseline": dict(), "drag_residual": dict(att_drag_residual=True),
            "drag_residual_unmodelled": dict(att_drag_residual=True, att_drag_modelled=False),
            "squal_sigma": dict(flow_sigma_from_squal=True),
            "both": dict(att_drag_residual=True, flow_sigma_from_squal=True)}
if len(sys.argv) > 1:
    settings = {k_: v_ for k_, v_ in settings.items() if k_ in sys.argv[1:]}
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
t0 = time.time()
for name, over in settings.items():
    sp = SensorParams()
    for k_, v_ in over.items():
        setattr(sp, k_, v_)
    r = {}
    for probe, A in [("passive", 0.0), ("dither30", 30.0)]:
        sim = Simulation(N_CONV, seed=11, sp=sp, wind_kwargs=dict(mean_speed=1.5, mean_dir="random", sigma_g=0.1, tau_w=4.0),
                         floor_kwargs=dict(n_patches=(0, 0)))
        wps = np.zeros((N_CONV, 2, 2)); wps[:, 1, 0] = 40.0
        sim.reset(waypoints=wps)
        logs = sim.run(20.0, A=np.radians(A), omega=2 * np.pi * 0.5)
        i5, iE = int(5.0 / sim.dt) - 1, -1
        nees = sim.est.nees(sim.body.v[:, :2], sim.wind.value2(), sim.body.k[:, :2], sim.sens.b_acc, sim.sens.lever)
        r[probe] = dict(dir_rms_5s=float(np.degrees(np.sqrt(np.mean(logs["dir_err"][i5] ** 2)))),
                        dir_rms_20s=float(np.degrees(np.sqrt(np.mean(logs["dir_err"][iE] ** 2)))),
                        w_err_20s=float(np.median(logs["w_err"][iE])),
                        nees_w_20s=float(np.mean(logs["w_err"][iE] ** 2 / logs["Pw"][iE])),
                        nees_full_20s=float(np.mean(nees)), v_err=float(np.median(logs["v_err"][iE])))
        print(f"{name:14s} {probe:9s} dir@5s {r[probe]['dir_rms_5s']:5.1f} dir@20s {r[probe]['dir_rms_20s']:5.1f} "
              f"NEES_w {r[probe]['nees_w_20s']:.2f} NEES {r[probe]['nees_full_20s']:.1f} [{time.time() - t0:.0f}s]", flush=True)
    for pol_name, pol in [("never", Never()), ("analytic30", AnalyticRule(lam=30))]:
        env = ProbeEnv(N_EVAL, seed=777, rule=pol, action_mode="rule")
        for k_, v_ in over.items():
            setattr(env.sim.sp, k_, v_)
        ret, cost, em = run_episode(env, lambda o: np.zeros((N_EVAL, 3)))
        r[pol_name] = dict(drift=float(np.mean(em["drift_total"])), drift_corr=float(np.mean(em["drift_corr_total"])),
                           path=float(np.mean(em["path_rms"])), yaw=float(np.mean(em["yaw_dev_rms_deg"])),
                           w_err=float(np.mean(em["w_err_mean"])))
        print(f"{name:14s} {pol_name:10s} drift {r[pol_name]['drift']:.3f} (corr {r[pol_name]['drift_corr']:.3f}) path {r[pol_name]['path']:.3f} "
              f"yaw {r[pol_name]['yaw']:.1f} [{time.time() - t0:.0f}s]", flush=True)
    res[name] = r
    json.dump(res, open(OUT, "w"), indent=1)
print("saved", OUT)
