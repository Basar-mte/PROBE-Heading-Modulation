"""Which mechanism makes a dither during a dropout useful: carouselling of body-fixed errors,
or continued wind-bias separation through the inertially propagated velocity?

Discriminating filter ("drag-only"): during a dropout the velocity process noise is inflated so
that inertial integration carries no velocity information; the velocity is then defined by the
drag model alone, v = w - R (a - b)/k. With this filter a dither during the dropout cannot add
wind-bias information (the velocity is unknown), so any benefit is carouselling, and the two-role
law (onset covariance + mean heading over the dropout) should predict the drift.

Cells: geometry {straight, turn} x filter {normal, drag-only} x dither before {0, 45 deg} x dither
during {0, 30, 60, 90, 120 deg}; 64 paired flights per cell; one ~6 s dropout.
Writes results/exp9_discriminate.json (run: python -u experiments/exp9_discriminate.py)."""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from probe.sim import Simulation
from probe.estimator import WindUKF, IV

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "results", "exp9_discriminate.json")
N = int(os.environ.get("PROBE_N_DISC", "64"))
T8 = np.zeros((8, 14))
T8[0:2, 2:4] = np.eye(2); T8[0:2, 4:6] = np.eye(2); T8[2:4, 8:10] = np.eye(2); T8[4:6, 6:8] = np.eye(2); T8[6:8, 12:14] = np.eye(2)


class DragOnlyInDropout(WindUKF):
    """Same filter, but while the flow is invalid the velocity process noise is huge (sigma 5 m/s per tick),
    so the velocity estimate is carried only by the accelerometer's drag model."""
    in_drop = None

    def predict(self, R_hat, f_T):
        super().predict(R_hat, f_T)
        if self.in_drop is not None and self.in_drop.any():
            add = np.zeros_like(self.P)
            add[:, 0, 0] = add[:, 1, 1] = 25.0
            self.P = self.P + add * self.in_drop[:, None, None]


def feasible_om(A):
    A = max(A, 1e-6)
    return float(np.clip(min(2 * np.pi * 0.5, 4.0 / A, np.sqrt(20.0 / A)), 2 * np.pi * 0.25, 2 * np.pi))


def run(geometry, filt, A_pre, A_d, seed=7):
    turn = geometry == "turn"
    wps = np.zeros((N, 3, 2)); wps[:, 1, 0] = 15.0; wps[:, 2, 0] = 15.0
    wps[:, 2, 1] = 15.0 if turn else 0.0
    if not turn:
        wps[:, 2, 0] = 30.0
    sim = Simulation(N, seed=seed, wind_kwargs=dict(mean_speed=1.5, mean_dir="random", sigma_g=0.15, tau_w=4.0),
                     floor_kwargs=dict(n_patches=(0, 0)))
    sim.reset(waypoints=wps)
    if filt == "dragonly":
        sim.est.__class__ = DragOnlyInDropout
        sim.est.in_drop = np.zeros(N, bool)
    fm = sim.floor
    fm.c[:] = 0; fm.r[:] = 1.0; fm.d[:] = 0
    fm.c[:, 0] = [15.0 if turn else 10.0, 0.0]; fm.r[:, 0] = 3.0; fm.d[:, 0] = 1.0
    st = dict(P=np.zeros((N, 8, 8)), k=np.ones(N), vair=np.zeros((N, 2)), z=np.zeros(N, complex), n=np.zeros(N), t0=np.zeros(N),
              pred=[], meas=[], rho=[])
    om_pre, om_d = feasible_om(np.radians(A_pre)), feasible_om(np.radians(A_d))

    def cb(s, out):
        v = out["flow_valid"]
        if filt == "dragonly":
            s.est.in_drop = ~v
        s.probe.command(A=np.where(v, np.radians(A_pre), np.radians(A_d)), omega=np.where(v, om_pre, om_d))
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
            st["rho"].append(float(abs(zb)))

    cb(sim, dict(flow_valid=np.ones(N, bool), starting=np.zeros(N, bool), ending=np.zeros(N, bool),
                 course=np.zeros(N), yaw_true=np.zeros(N), drift_ending=np.zeros(N)))
    sim.run(40.0, callback=cb, keys=["t"])
    return dict(pred=st["pred"], meas=st["meas"], rho=st["rho"], drift=sim.drift_total.tolist())


res = json.load(open(OUT)) if os.path.exists(OUT) and len(sys.argv) > 1 and sys.argv[1] == "resume" else {}
t0 = time.time()
for geometry in ["straight", "turn"]:
    for filt in ["normal", "dragonly"]:
        for A_pre in [0, 45]:
            for A_d in [0, 30, 60, 90, 120]:
                key = f"{geometry}/{filt}/pre{A_pre}/during{A_d}"
                if key in res:
                    continue
                r = run(geometry, filt, A_pre, A_d)
                r.update(mean_pred=float(np.mean(r["pred"])) if r["pred"] else float("nan"),
                         mean_meas=float(np.mean(r["meas"])) if r["meas"] else float("nan"),
                         mean_rho=float(np.mean(r["rho"])) if r["rho"] else float("nan"), mean_drift=float(np.mean(r["drift"])))
                res[key] = r
                print(f"{key:36s} rho_d {r['mean_rho']:.2f}  law E|dp|^2 {r['mean_pred']:.3f}  measured {r['mean_meas']:.3f}  "
                      f"mean drift {r['mean_drift']:.3f} m  [{time.time() - t0:.0f}s]", flush=True)
                json.dump(res, open(OUT, "w"))
for filt in ["normal", "dragonly"]:
    keys = [k for k in res if f"/{filt}/" in k]
    x = np.array([res[k]["mean_pred"] for k in keys]); y = np.array([res[k]["mean_meas"] for k in keys])
    A = np.c_[x, np.ones_like(x)]
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    r2 = 1 - np.sum((y - A @ coef) ** 2) / np.sum((y - y.mean()) ** 2)
    res[f"fit/{filt}"] = dict(scale=float(coef[0]), offset=float(coef[1]), r2=float(r2), corr=float(np.corrcoef(x, y)[0, 1]))
    print(f"law vs measured ({filt} filter): measured = {coef[0]:.3f} * law + {coef[1]:.3f}, R^2 = {r2:.3f}, r = {res[f'fit/{filt}']['corr']:.3f}")
json.dump(res, open(OUT, "w"))
print("saved", OUT)
