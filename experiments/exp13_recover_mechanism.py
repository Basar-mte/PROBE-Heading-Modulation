"""Recoverability against carouselling, by dropout length, in a controlled corridor.

A straight 30 m corridor with a single texture-less patch centred on the path; its radius sets the dropout
length (about 3, 6, 9 and 13 s at 0.7 m/s). In each length a 2 x 2 design on paired flights:
  filter   original (position integrated outside the filter)  |  position-state filter
  heading  hold the course                                    |  dither of A_d during the dropout only
A_d is the dropout-dither amplitude selected under the position-state filter on training flights.
A fifth cell repeats the position-state filter without body-fixed error sources (no slow attitude error, no
accelerometer bias) to show what the reacquisition update cannot recover is the body-fixed part.
Settled drift: position-error change from the dropout's start to 1 s after the flow returns.
Writes results/exp13_recover_mechanism.json and, for the time-series figure, three example flights per cell.
Usage: python -u experiments/exp13_recover_mechanism.py [n_workers]
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from multiprocessing import Pool

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "exp13_recover_mechanism.json")
N = int(os.environ.get("PROBE_N_MECH", "64"))
RADII = [1.0, 2.0, 3.0, 4.5]


def run(cell):
    import numpy as np
    from probe.params import SensorParams
    from probe.sim import Simulation
    radius, est, dither, body = cell
    A_d = np.radians(json.load(open(os.path.join(ROOT, "results", "recover", "tune2.json")))["best"]["pos_dropdither_A"]["A"])
    om_d = min(np.pi, 4.0 / A_d, np.sqrt(20.0 / A_d))
    sp = SensorParams()
    if not body:
        sp.att_slow_sigma = 0.0
        sp.acc_bias0 = 0.0
        sp.acc_bias_rw = 0.0
    wps = np.zeros((N, 3, 2)); wps[:, 1, 0] = 15.0; wps[:, 2, 0] = 32.0
    sim = Simulation(N, seed=11, sp=sp, estimator=est, wind_kwargs=dict(mean_speed=1.5, mean_dir="random", sigma_g=0.15, tau_w=4.0),
                     floor_kwargs=dict(n_patches=(0, 0)))
    sim.reset(waypoints=wps)
    fm = sim.floor
    fm.c[:] = 0; fm.r[:] = 1.0; fm.d[:] = 0
    fm.c[:, 0] = [14.0, 0.0]; fm.r[:, 0] = radius; fm.d[:, 0] = 1.0
    keep = 3
    ts = dict(t=[], e=[], valid=[], yaw=[])

    def cb(s, out):
        v = out["flow_valid"]
        A = np.where(v, 0.0, A_d) if dither else np.zeros(N)
        s.probe.command(A=A, omega=np.full(N, om_d))
        ts["t"].append(out["t"]); ts["e"].append(out["e_p"][:keep].tolist()); ts["valid"].append(v[:keep].tolist())
        ts["yaw"].append(out["yaw_dev"][:keep].tolist())

    cb(sim, dict(flow_valid=np.ones(N, bool), t=0.0, e_p=np.zeros((N, 2)), yaw_dev=np.zeros(N)))
    sim.run(44.0, callback=cb, keys=["t"])
    # settle any dropout still pending at the end
    e = sim.est.p_hat - sim.body.p[:, :2]
    settled = sim.drift_settled_total + np.where(sim.settle_pend | sim.in_dropout, np.linalg.norm(e - sim.settle_e0, axis=1), 0.0)
    return cell, dict(settled=settled.tolist(), at_reacq=sim.drift_total.tolist(), drop_s=sim.drop_duration.tolist(),
                      n_drop=sim.drop_count.tolist(), ts={k: v[::5] for k, v in ts.items()})


if __name__ == "__main__":
    import numpy as np
    from probe.stats import paired_summary
    cells = [(r, est, d, True) for r in RADII for est in ["ukf", "ukf_pos"] for d in [False, True]]
    cells += [(r, "ukf_pos", d, False) for r in RADII for d in [False, True]]
    t0 = time.time()
    res = {}
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    with Pool(nw, maxtasksperchild=1) as p:
        for cell, r in p.imap_unordered(run, cells):
            res["|".join(map(str, cell))] = r
            print(f"r={cell[0]} {cell[1]:8s} dither={cell[2]!s:5s} body={cell[3]!s:5s} dropout {np.mean(r['drop_s']):5.1f}s "
                  f"settled {np.mean(r['settled']):.3f}  at reacq {np.mean(r['at_reacq']):.3f}  [{time.time() - t0:.0f}s]", flush=True)
    json.dump(dict(radii=RADII, N=N, cells=res), open(OUT, "w"))
    print("\npaired effects of the dither (settled drift):")
    for rad in RADII:
        for est in ["ukf", "ukf_pos"]:
            a = res[f"{rad}|{est}|False|True"]["settled"]; b = res[f"{rad}|{est}|True|True"]["settled"]
            s = paired_summary(a, b)
            print(f"  r={rad} {est:8s} hold {np.mean(a):.3f} -> dither {np.mean(b):.3f}  ({s['rel']:+.1f} %, p={s['p_perm']:.4f})")
        a = res[f"{rad}|ukf|False|True"]["settled"]; b = res[f"{rad}|ukf_pos|False|True"]["settled"]
        print(f"  r={rad} filter effect at held course: {np.mean(a):.3f} -> {np.mean(b):.3f}")
