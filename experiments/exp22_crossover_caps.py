"""Crossover test at further yaw-rate caps (predictions: results/exp22_crossover_caps_prediction.json, written first).

Straight corridor with uniform texture (no low-texture patch), position-state filter, wind as in exp13. Each flight
meets one dropout, imposed by switching the optic flow off at t0 = 14 s for an exact length T_i; the estimator, the
probe, and the drift bookkeeping all see the switched-off flow. For each yaw-rate cap R in {2, 3, 4} rad/s, with P_R the
period of the fastest feasible 90 deg dither, and each multiple m in {0.75, 1, 1.5, 2, 3}, one cell of 128 paired
flights (seed 31, identical draws in every cell) with lengths spread evenly over one dither period,
T_i = P_R (m + u_i), u_i = (i + 0.5)/128 - 0.5:
  hold    the course is held through the dropout;
  dither  a 90 deg sinusoid at the fastest frequency within R and 20 rad/s^2, flown only while the flow is out.
Settled drift: position-error change from the dropout's start to 1 s after the flow returns.
Writes results/exp22_crossover_caps.json.
Usage: python -u experiments/exp22_crossover_caps.py [n_workers]
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from multiprocessing import Pool

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "exp22_crossover_caps.json")
N = 128
SEED = 31
T0 = 14.0
CAPS = [2.0, 3.0, 4.0]
MULTS = [0.75, 1.0, 1.5, 2.0, 3.0]
A_DEG = 90.0


def run(cell):
    import numpy as np
    from probe.params import SensorParams
    from probe.sim import Simulation
    from probe.recovery_theory import omega_max
    cap, m, dither = cell
    A_d = np.radians(A_DEG)
    om_d = omega_max(A_d, rate=cap)
    P = 2 * np.pi / om_d
    T = P * (m + (np.arange(N) + 0.5) / N - 0.5)
    wps = np.zeros((N, 3, 2)); wps[:, 1, 0] = 15.0; wps[:, 2, 0] = 34.0
    sim = Simulation(N, seed=SEED, sp=SensorParams(), estimator="ukf_pos",
                     wind_kwargs=dict(mean_speed=1.5, mean_dir="random", sigma_g=0.15, tau_w=4.0),
                     floor_kwargs=dict(n_patches=(0, 0)))
    sim.reset(waypoints=wps)
    fm = sim.floor
    fm.c[:] = 0; fm.r[:] = 1.0; fm.d[:] = 0
    meas_orig = sim.sens.measure

    def measure(*a, **k):
        out = meas_orig(*a, **k)
        t = sim.t                              # already advanced to this tick's time
        off = (t > T0) & (t <= T0 + T)
        out["flow_valid"] = out["flow_valid"] & ~off
        return out

    sim.sens.measure = measure
    natural = np.zeros(N, int)
    peak = np.zeros(N)

    def cb(s, out):
        v = out["flow_valid"]
        A = np.where(v, 0.0, A_d) if dither else np.zeros(N)
        s.probe.command(A=A, omega=np.full(N, om_d))
        peak[:] = np.maximum(peak, np.abs(s.body.om[:, 2]))

    cb(sim, dict(flow_valid=np.ones(N, bool)))
    t_end = T0 + float(T.max()) + 2.5
    sim.run(t_end, callback=cb, keys=["t"])
    e = sim.est.p_hat - sim.body.p[:, :2]
    settled = sim.drift_settled_total + np.where(sim.settle_pend | sim.in_dropout, np.linalg.norm(e - sim.settle_e0, axis=1), 0.0)
    return cell, dict(settled=settled.tolist(), drop_s=np.asarray(sim.drop_duration).tolist(), T=T.tolist(),
                      n_drop=np.asarray(sim.drop_count).tolist(), omega=float(om_d), period=float(P),
                      peak_yaw_rate_p99=float(np.percentile(peak, 99)))


if __name__ == "__main__":
    import numpy as np
    from probe.stats import paired_summary
    pred = os.path.join(ROOT, "results", "exp22_crossover_caps_prediction.json")
    assert os.path.exists(pred), "write the predictions first (exp22_crossover_caps_predict.py)"
    cells = [(c, m, d) for c in CAPS for m in MULTS for d in (False, True)]
    cells.sort(key=lambda x: -(x[1] / x[0]))     # longest flights first
    t0 = time.time()
    res = {}
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    with Pool(nw, maxtasksperchild=1) as p:
        for cell, r in p.imap_unordered(run, cells):
            res[f"{cell[0]}|{cell[1]}|{cell[2]}"] = r
            print(f"cap={cell[0]} m={cell[1]} dither={cell[2]!s:5s} dropout {np.mean(r['drop_s']):5.2f}s (set {np.mean(r['T']):5.2f}) "
                  f"n_drop {np.mean(r['n_drop']):.2f} settled {np.mean(r['settled']):.3f} p99 yaw rate {r['peak_yaw_rate_p99']:.2f} "
                  f"[{time.time() - t0:.0f}s]", flush=True)
    json.dump(dict(caps=CAPS, mults=MULTS, N=N, seed=SEED, t0=T0, A_deg=A_DEG, cells=res), open(OUT, "w"))
    P = json.load(open(pred))
    print("\npaired effect of the dither (settled drift):")
    for c in CAPS:
        for m in MULTS:
            a = res[f"{c}|{m}|False"]["settled"]; b = res[f"{c}|{m}|True"]["settled"]
            s = paired_summary(a, b)
            print(f"  cap {c} m={m} hold {np.mean(a):.3f} -> dither {np.mean(b):.3f} ({s['rel']:+.1f} %, p={s['p_perm']:.4f}); "
                  f"predicted {P['cells'][f'{c}|{m}']['pred_rel']:+.1f} %")
