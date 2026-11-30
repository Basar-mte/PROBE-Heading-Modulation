"""Validation of the two-role dither law.

For every dropout, the law predicts the dead-reckoning drift from (i) the filter covariance of
(w, b, k, e) at dropout onset and (ii) the mean of R(psi) over the dropout:
    dv = dw + R_bar (db + de - diag(v_air) dk)/k,   E|dp|^2 ~ T_d^2 tr(U P U^T)
The test sweeps the dither before (0 or 45 deg) and during (0..120 deg) a single ~6 s dropout,
on a straight segment and across a 90 deg turn, 64 paired flights per cell, and compares
predicted and measured mean squared drift per cell (one global scale and offset; the offset
absorbs the probe-independent noise and inertial terms the law does not model).
Writes results/exp8_dither_law.json (run: python -u experiments/exp8_dither_law.py)."""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from probe.sim import Simulation

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "results", "exp8_dither_law.json")
N = int(os.environ.get("PROBE_N_LAW", "64"))
T8 = np.zeros((8, 14))
T8[0:2, 2:4] = np.eye(2); T8[0:2, 4:6] = np.eye(2); T8[2:4, 8:10] = np.eye(2); T8[4:6, 6:8] = np.eye(2); T8[6:8, 12:14] = np.eye(2)


def feasible_om(A):
    A = max(A, 1e-6)
    return float(np.clip(min(2 * np.pi * 0.5, 4.0 / A, np.sqrt(20.0 / A)), 2 * np.pi * 0.25, 2 * np.pi))


def run(geometry, A_pre, A_d, seed=7):
    turn = geometry == "turn"
    wps = np.zeros((N, 3, 2)); wps[:, 1, 0] = 15.0; wps[:, 2, 0] = 15.0
    wps[:, 2, 1] = 15.0 if turn else 0.0
    if not turn:
        wps[:, 2, 0] = 30.0
    sim = Simulation(N, seed=seed, wind_kwargs=dict(mean_speed=1.5, mean_dir="random", sigma_g=0.15, tau_w=4.0),
                     floor_kwargs=dict(n_patches=(0, 0)))
    sim.reset(waypoints=wps)
    fm = sim.floor
    fm.c[:] = 0; fm.r[:] = 1.0; fm.d[:] = 0
    fm.c[:, 0] = [15.0 if turn else 10.0, 0.0]; fm.r[:, 0] = 3.0; fm.d[:, 0] = 1.0
    st = dict(P=np.zeros((N, 8, 8)), k=np.ones(N), vair=np.zeros((N, 2)), z=np.zeros(N, complex), n=np.zeros(N), t0=np.zeros(N),
              pred=[], meas=[], rho=[], dur=[])
    om_pre, om_d = feasible_om(np.radians(A_pre)), feasible_om(np.radians(A_d))

    def cb(s, out):
        v = out["flow_valid"]
        A = np.where(v, np.radians(A_pre), np.radians(A_d))
        om = np.where(v, om_pre, om_d)
        s.probe.command(A=A, omega=om)
        start, end = out["starting"], out["ending"]
        if start.any():
            P8 = np.einsum("ij,njk,lk->nil", T8, s.est.P, T8)
            k = np.maximum(np.abs(s.est.k).mean(axis=1), 0.05)
            c, sn = np.cos(out["course"]), np.sin(out["course"])
            dvw = s.est.v - s.est.w
            vb = np.stack([c * dvw[:, 0] + sn * dvw[:, 1], -sn * dvw[:, 0] + c * dvw[:, 1]], axis=1)
            st["P"][start] = P8[start]; st["k"][start] = k[start]; st["vair"][start] = vb[start]
            st["z"][start] = 0; st["n"][start] = 0; st["t0"][start] = s.t
        indrop = ~v
        st["z"][indrop] += np.exp(1j * out["yaw_true"][indrop]); st["n"][indrop] += 1
        for i in np.where(end)[0]:
            if st["n"][i] < 20:
                continue
            zb = st["z"][i] / st["n"][i]
            Rb = np.array([[zb.real, -zb.imag], [zb.imag, zb.real]])
            k_ = st["k"][i]
            U = np.zeros((2, 8)); U[:, 0:2] = np.eye(2); U[:, 2:4] = Rb / k_
            U[:, 4:6] = -Rb * st["vair"][i][None, :] / k_; U[:, 6:8] = Rb / k_
            Td = s.t - st["t0"][i]
            st["pred"].append(float(Td ** 2 * np.trace(U @ st["P"][i] @ U.T)))
            st["meas"].append(float(out["drift_ending"][i] ** 2))
            st["rho"].append(float(abs(zb))); st["dur"].append(float(Td))

    cb(sim, dict(flow_valid=np.ones(N, bool), starting=np.zeros(N, bool), ending=np.zeros(N, bool),
                 course=np.zeros(N), yaw_true=np.zeros(N), drift_ending=np.zeros(N)))
    sim.run(40.0, callback=cb, keys=["t"])
    return dict(pred=st["pred"], meas=st["meas"], rho=st["rho"], dur=st["dur"], drift=sim.drift_total.tolist())


res = {}
t0 = time.time()
for geometry in ["straight", "turn"]:
    for A_pre in [0, 45]:
        for A_d in [0, 30, 60, 90, 120]:
            r = run(geometry, A_pre, A_d)
            key = f"{geometry}/pre{A_pre}/during{A_d}"
            r.update(mean_pred=float(np.mean(r["pred"])), mean_meas=float(np.mean(r["meas"])), mean_rho=float(np.mean(r["rho"])),
                     mean_drift=float(np.mean(r["drift"])))
            res[key] = r
            print(f"{key:28s} rho_d {r['mean_rho']:.2f}  predicted E|dp|^2 {r['mean_pred']:.3f}  measured {r['mean_meas']:.3f}  "
                  f"mean drift {r['mean_drift']:.3f} m  [{time.time() - t0:.0f}s]", flush=True)
            json.dump(res, open(OUT, "w"))
keys = list(res)
x = np.array([res[k]["mean_pred"] for k in keys]); y = np.array([res[k]["mean_meas"] for k in keys])
A = np.c_[x, np.ones_like(x)]
coef, *_ = np.linalg.lstsq(A, y, rcond=None)
yhat = A @ coef
r2 = 1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)
res["fit"] = dict(scale=float(coef[0]), offset=float(coef[1]), r2=float(r2), corr=float(np.corrcoef(x, y)[0, 1]))
print(f"cell-level fit: measured = {coef[0]:.3f} * predicted + {coef[1]:.3f},  R^2 = {r2:.3f},  r = {res['fit']['corr']:.3f}")
json.dump(res, open(OUT, "w"))
print("saved", OUT)
