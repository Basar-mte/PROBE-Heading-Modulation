"""Formal filter-consistency test (average NEES against chi-square acceptance bounds).
(a) Re-analyse the corridor Monte Carlo of exp2: fraction of time after 5 s that the average
    wind NEES lies inside the 95 % bounds for 2 dof and N runs.
(b) Gust-model match: gusty truth (sigma_g = 0.4 m/s, tau = 4 s) with the filter's gust model
    at the default (0.3 m/s) and matched (0.4 m/s), passive and 30 deg dither; wind NEES and the
    12-dim NEES over time.
Writes results/exp5_consistency.json (run: python -u experiments/exp5_consistency.py)."""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from probe.sim import Simulation
from probe.stats import nees_bounds

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "results", "exp5_consistency.json")
res = {}
# ---------------------------------------------------------------- (a)
Z = np.load(os.path.join(ROOT, "results", "exp2_estimator.npz"))
lo, hi = nees_bounds(2, 200)
res["bounds_w_N200"] = (lo, hi)
for regime in ["steady", "gusty"]:
    for probe in ["passive", "dither15", "dither30", "dither60", "dither90"]:
        k = f"conv/{regime}/{probe}"
        if k + "/nees_w" not in Z:
            continue
        t, n = Z[k + "/t"], Z[k + "/nees_w"]
        sel = t > 5.0
        res[k] = dict(mean_nees_w=float(n[sel].mean()), frac_inside=float(np.mean((n[sel] >= lo) & (n[sel] <= hi))),
                      frac_above=float(np.mean(n[sel] > hi)), frac_below=float(np.mean(n[sel] < lo)))
        print(f"(a) {k:26s} mean NEES_w {res[k]['mean_nees_w']:.2f}  inside [{lo:.2f},{hi:.2f}] {100 * res[k]['frac_inside']:.0f} %  "
              f"above {100 * res[k]['frac_above']:.0f} %  below {100 * res[k]['frac_below']:.0f} %", flush=True)

# ---------------------------------------------------------------- (b)
N = int(os.environ.get("PROBE_N_CONS", "100"))
lo, hi = nees_bounds(2, N)
lo12, hi12 = nees_bounds(12, N)
res["bounds_w"] = (lo, hi); res["bounds_full"] = (lo12, hi12)
t0 = time.time()
for sgf, tag in [(0.3, "default"), (0.4, "matched")]:
    for probe, A in [("passive", 0.0), ("dither30", 30.0)]:
        sim = Simulation(N, seed=31, wind_kwargs=dict(mean_speed=1.5, mean_dir="random", sigma_g=0.4, tau_w=4.0),
                         floor_kwargs=dict(n_patches=(0, 0)), est_kwargs=dict(sigma_gf=sgf, tau_f=4.0))
        wps = np.zeros((N, 2, 2)); wps[:, 1, 0] = 40.0
        sim.reset(waypoints=wps)
        sim.probe.command(A=np.full(N, np.radians(A)), omega=np.full(N, 2 * np.pi * 0.5))
        nw, nf, tt = [], [], []
        for i in range(3000):
            out = sim.tick()
            if (i + 1) % 25 == 0:
                e_ = sim.sens.att_err  # slow roll/pitch error (rad); filter state e is its specific-force equivalent
                e_true = np.stack([-9.81 * e_[:, 1], 9.81 * e_[:, 0]], axis=1)   # same map as eps = (b_y, -b_x)/g
                n_full = sim.est.nees(sim.body.v[:, :2], sim.wind.value2(), sim.body.k[:, :2], sim.sens.b_acc, sim.sens.lever,
                                      e_true=e_true)
                nw.append(float(np.mean(out["w_err"] ** 2 / out["Pw"])))
                nf.append(float(np.mean(n_full)))
                tt.append(sim.t)
        nw, nf, tt = np.array(nw), np.array(nf), np.array(tt)
        sel = tt > 5.0
        key = f"gust_{tag}/{probe}"
        res[key] = dict(sigma_gf=sgf, mean_nees_w=float(nw[sel].mean()), frac_inside_w=float(np.mean((nw[sel] >= lo) & (nw[sel] <= hi))),
                        mean_nees_full=float(nf[sel].mean()), frac_inside_full=float(np.mean((nf[sel] >= lo12) & (nf[sel] <= hi12))),
                        t=tt.tolist(), nees_w=nw.tolist(), nees_full=nf.tolist())
        print(f"(b) {key:22s} NEES_w {res[key]['mean_nees_w']:.2f} inside {100 * res[key]['frac_inside_w']:.0f} %   "
              f"NEES_12 {res[key]['mean_nees_full']:.1f} [{lo12:.1f},{hi12:.1f}] inside {100 * res[key]['frac_inside_full']:.0f} %  [{time.time() - t0:.0f}s]", flush=True)
        json.dump(res, open(OUT, "w"))
print("saved", OUT)
