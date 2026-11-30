"""The optimal carousel in the controlled corridor, by dropout length (pre-registered: results/prereg_carousel.md).

Same corridor, seed and dropout lengths as exp13_recover_mechanism.py (single texture-less patch; radii 1, 2, 3 and
4.5 m give dropouts of about 1.9, 3.8, 5.8 and 8.5 s), position-state filter only, 64 paired flights per cell:
  hold     hold the course (reproduces exp13's ukf_pos / no-dither cells)
  dither   dropout dither at the selected 90 deg (reproduces exp13's ukf_pos / dither cells)
  spin     uniform yaw rotation at 4 rad/s during the dropout
  recip    reciprocating full turns at 4 rad/s
Second block: the same four at the 5.8 s length with a gyro scale-factor error of 0.5 % (1 sigma per axis); every
other draw identical. Besides the settled drift we record the position-estimate error at the end of the flight,
which a heading error left by the dropout keeps growing.
Writes results/exp17_corridor.json. Usage: python -u experiments/exp17_corridor.py [n_workers]
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from multiprocessing import Pool

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "exp17_corridor.json")
N = int(os.environ.get("PROBE_N_MECH", "64"))
RADII = [1.0, 2.0, 3.0, 4.5]
POLS = ["hold", "dither", "spin", "recip"]


def run(cell):
    import numpy as np
    from probe.params import SensorParams
    from probe.sim import Simulation
    radius, pol, scale = cell
    A_d = np.radians(json.load(open(os.path.join(ROOT, "results", "recover", "tune2.json")))["best"]["pos_dropdither_A"]["A"])
    om_d = min(np.pi, 4.0 / A_d, np.sqrt(20.0 / A_d))
    sp = SensorParams()
    sp.gyro_scale = scale
    wps = np.zeros((N, 3, 2)); wps[:, 1, 0] = 15.0; wps[:, 2, 0] = 32.0
    sim = Simulation(N, seed=11, sp=sp, estimator="ukf_pos", wind_kwargs=dict(mean_speed=1.5, mean_dir="random", sigma_g=0.15, tau_w=4.0),
                     floor_kwargs=dict(n_patches=(0, 0)))
    sim.reset(waypoints=wps)
    fm = sim.floor
    fm.c[:] = 0; fm.r[:] = 1.0; fm.d[:] = 0
    fm.c[:, 0] = [14.0, 0.0]; fm.r[:, 0] = radius; fm.d[:, 0] = 1.0
    if pol in ("spin", "recip"):
        sim.probe.car_A[:] = np.pi
        sim.probe.car_mode[:] = 1 if pol == "spin" else 2
    yaw2, nyaw = np.zeros(N), np.zeros(N)

    def cb(s, out):
        v = out["flow_valid"]
        A = np.where(v, 0.0, A_d) if pol == "dither" else np.zeros(N)
        s.probe.command(A=A, omega=np.full(N, om_d))
        d = ~v
        yaw2[d] += np.asarray(out["yaw_dev"])[d] ** 2
        nyaw[d] += 1

    cb(sim, dict(flow_valid=np.ones(N, bool), t=0.0, e_p=np.zeros((N, 2)), yaw_dev=np.zeros(N)))
    sim.run(44.0, callback=cb, keys=["t"])
    e = sim.est.p_hat - sim.body.p[:, :2]
    settled = sim.drift_settled_total + np.where(sim.settle_pend | sim.in_dropout, np.linalg.norm(e - sim.settle_e0, axis=1), 0.0)
    return cell, dict(settled=settled.tolist(), at_reacq=sim.drift_total.tolist(), drop_s=sim.drop_duration.tolist(),
                      end_err=np.linalg.norm(e, axis=1).tolist(),
                      yaw_rms_drop_deg=np.degrees(np.sqrt(yaw2 / np.maximum(nyaw, 1))).tolist())


if __name__ == "__main__":
    import numpy as np
    from probe.stats import paired_summary
    cells = [(r, p, 0.0) for r in RADII for p in POLS] + [(3.0, p, 0.005) for p in POLS]
    t0 = time.time()
    res = {}
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    with Pool(nw, maxtasksperchild=1) as p:
        for cell, r in p.imap_unordered(run, cells):
            res["|".join(map(str, cell))] = r
            print(f"r={cell[0]} {cell[1]:6s} scale={cell[2]}  dropout {np.mean(r['drop_s']):5.1f}s  settled {np.mean(r['settled']):.3f}"
                  f"  end err {np.mean(r['end_err']):.3f}  yaw RMS {np.mean(r['yaw_rms_drop_deg']):.0f} deg  [{time.time() - t0:.0f}s]", flush=True)
    json.dump(dict(radii=RADII, N=N, cells=res), open(OUT, "w"))
    print("\npaired effects against holding the course (settled drift):")
    for rad in RADII:
        a = res[f"{rad}|hold|0.0"]["settled"]
        for pol in POLS[1:]:
            b = res[f"{rad}|{pol}|0.0"]["settled"]
            s = paired_summary(a, b)
            print(f"  r={rad} {pol:6s} {np.mean(a):.3f} -> {np.mean(b):.3f}  ({s['rel']:+.1f} %, p={s['p_perm']:.4f})")
    print("\ngyro scale factor 0.5 %, r=3 (settled drift / end error):")
    for pol in POLS:
        a, b = res[f"3.0|{pol}|0.0"], res[f"3.0|{pol}|0.005"]
        print(f"  {pol:6s} settled {np.mean(a['settled']):.3f} -> {np.mean(b['settled']):.3f}   end err {np.mean(a['end_err']):.3f} -> {np.mean(b['end_err']):.3f}")
