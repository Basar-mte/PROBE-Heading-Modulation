"""Two roles of the dither, separated by a controlled experiment.
A single long dropout (~6 s) on a straight segment or across a 90 deg turn. The 45 deg dither is
switched by the flow state: never, only while flow is valid ("before"), only during the dropout
("during"), or always. Paired flights (same seeds) in each cell. Repeated with the body-fixed error
sources removed (no slow attitude error, no accelerometer bias) to test whether the benefit of
dithering during a dropout is carouselling of body-fixed errors.
Writes results/exp7_mechanism.json (run: python -u experiments/exp7_mechanism.py)."""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from probe.params import SensorParams
from probe.sim import Simulation
from probe.stats import paired_summary

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "results", "exp7_mechanism.json")
N = int(os.environ.get("PROBE_N_MECH", "96"))
A_ON = np.radians(45.0)
res = {}
t0 = time.time()


def run(geometry, mode, body_errors=True, seed=7):
    sp = SensorParams()
    if not body_errors:
        sp.att_slow_sigma = 0.0
        sp.acc_bias0 = 0.0
        sp.acc_bias_rw = 0.0
    turn = geometry == "turn"
    wps = np.zeros((N, 3, 2)); wps[:, 1, 0] = 15.0; wps[:, 2, 0] = 15.0
    wps[:, 2, 1] = 15.0 if turn else 0.0
    if not turn:
        wps[:, 2, 0] = 30.0
    sim = Simulation(N, seed=seed, sp=sp, wind_kwargs=dict(mean_speed=1.5, mean_dir="random", sigma_g=0.15, tau_w=4.0),
                     floor_kwargs=dict(n_patches=(0, 0)))
    sim.reset(waypoints=wps)
    fm = sim.floor
    fm.c[:] = 0; fm.r[:] = 1.0; fm.d[:] = 0
    fm.c[:, 0] = [15.0 if turn else 10.0, 0.0]; fm.r[:, 0] = 3.0; fm.d[:, 0] = 1.0

    def cb(s, out):
        v = out["flow_valid"]
        if mode == "never":
            A = np.zeros(N)
        elif mode == "always":
            A = np.full(N, A_ON)
        elif mode == "before":
            A = np.where(v, A_ON, 0.0)
        else:  # during
            A = np.where(v, 0.0, A_ON)
        s.probe.command(A=A, omega=np.full(N, 2 * np.pi * 0.5))

    cb(sim, dict(flow_valid=np.ones(N, bool)))
    sim.run(40.0, callback=cb, keys=["t"])
    return sim.drift_total.copy(), sim.drift_total_corr.copy(), sim.drop_duration.copy()


for body_errors in [True, False]:
    for geometry in ["straight", "turn"]:
        cell = {}
        for mode in ["never", "before", "during", "always"]:
            d, dc, dur = run(geometry, mode, body_errors)
            cell[mode] = dict(drift=d.tolist(), drift_corr=dc.tolist(), mean=float(d.mean()), median=float(np.median(d)), drop_s=float(dur.mean()))
            print(f"body_errors={body_errors!s:5s} {geometry:8s} {mode:7s} drift mean {d.mean():.3f} median {np.median(d):.3f}  "
                  f"(heading-corrected {dc.mean():.3f})  dropout {dur.mean():.1f}s  [{time.time() - t0:.0f}s]", flush=True)
        for mode in ["before", "during", "always"]:
            s = paired_summary(cell["never"]["drift"], cell[mode]["drift"])
            cell[mode]["vs_never"] = s
            print(f"    {mode:7s} vs never: {s['diff']:+.3f} m [{s['ci'][0]:+.3f},{s['ci'][1]:+.3f}] ({s['rel']:+.1f} %) p={s['p_perm']:.4f}", flush=True)
        res[f"{'with' if body_errors else 'without'}_body_errors/{geometry}"] = cell
        json.dump(res, open(OUT, "w"))
print("saved", OUT)
