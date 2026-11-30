"""Focused drift scenarios: does the wind estimate matter for dead reckoning?
(run: python -u tests/scenario_drift.py)"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from probe.sim import Simulation


def scenario(name, N=64, A=0.0, f=0.5, seed=7, turn=True, step=None, patch_at="turn", sigma_g=0.15, radius=1.2,
             est="ukf", T=40.0):
    wps = np.zeros((N, 3, 2)); wps[:, 1, 0] = 15.0; wps[:, 2, 0] = 15.0; wps[:, 2, 1] = 15.0 if turn else 0.0
    if not turn:
        wps[:, 2, 0] = 30.0
    wk = dict(mean_speed=1.5, mean_dir="random", sigma_g=sigma_g, tau_w=4.0)
    if step is not None:
        wk.update(step_time=step[0], step_angle=step[1])
    sim = Simulation(N, seed=seed, wind_kwargs=wk, floor_kwargs=dict(n_patches=(0, 0)), estimator=est)
    sim.reset(waypoints=wps)
    fm = sim.floor
    fm.c[:] = 0; fm.r[:] = 1.0; fm.d[:] = 0
    cx = 15.0 if patch_at == "turn" else 10.0
    fm.c[:, 0] = [cx, 0.0]; fm.r[:, 0] = radius; fm.d[:, 0] = 1.0
    logs = sim.run(T, A=np.radians(A), omega=2 * np.pi * f)
    drift = sim.drift_total
    extra = ""
    if est == "ukf":
        i = int(19 / sim.dt)
        extra = f"w err@19s {np.median(logs['w_err'][i]):.2f}  "
        drop = ~logs["flow_valid"]
        if drop.any():
            extra += f"NEES_v(drop) {np.mean(logs['v_err'][drop] ** 2 / (2 * logs['Pv'][drop] + 1e-9)):.2f} (exp 1) "
    print(f"{name:38s} {est:8s} A={A:3.0f} r={radius}: drop {sim.drop_duration.mean():.1f}s  drift med {np.median(drift):.3f} mean {drift.mean():.3f} p90 {np.percentile(drift, 90):.3f} m  {extra}"
          f"path RMS {np.sqrt(np.mean(logs['pos_err_true'] ** 2)):.3f}  v err in drop {np.mean(logs['v_err'][~logs['flow_valid']]):.3f}", flush=True)


if __name__ == "__main__":
    quick = len(sys.argv) > 1 and sys.argv[1] == "quick"
    if quick:
        for r in [1.2, 3.0]:
            scenario("dropout overlapping 90deg turn", A=0, radius=r, est="inertial")
            for A in [0, 45]:
                scenario("dropout overlapping 90deg turn", A=A, radius=r)
        scenario("dropout on straight, no turn", A=0, radius=3.0, est="inertial", turn=False, patch_at="straight")
        for A in [0, 45]:
            scenario("dropout on straight, no turn", A=A, turn=False, patch_at="straight", radius=3.0)
        raise SystemExit
    for r in [1.2, 3.0]:
        scenario("dropout overlapping 90deg turn", A=0, radius=r, est="inertial")
        for A in [0, 45, 90]:
            scenario("dropout overlapping 90deg turn", A=A, f=0.5 if A < 90 else 0.4, radius=r)
    for r in [1.2, 3.0]:
        scenario("dropout on straight, no turn", A=0, radius=r, est="inertial", turn=False, patch_at="straight")
        for A in [0, 45]:
            scenario("dropout on straight, no turn", A=A, turn=False, patch_at="straight", radius=r)
    scenario("wind step @8s, dropout straight @14s", A=0, turn=False, patch_at="straight", step=(8.0, np.radians(90)), radius=3.0)
    scenario("wind step @8s, dropout straight @14s", A=45, turn=False, patch_at="straight", step=(8.0, np.radians(90)), radius=3.0)
