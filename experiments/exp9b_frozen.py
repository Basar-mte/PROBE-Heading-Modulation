"""Second discriminating test of the in-dropout dither mechanism, cleaner than the drag-only filter.

"Frozen" filter: while the flow is invalid, the accelerometer update may correct only the velocity;
the wind, gust, drag, bias, offset and attitude states are held as Schmidt consider states (their gain
rows are zeroed and the covariance is updated with the matching suboptimal-gain formula). Inertial
propagation is untouched, so carouselling (rotation of the body-fixed errors with the heading) still
acts, but no wind-bias information can be gained during the dropout. If the in-dropout dither benefit
survives freezing, it is carouselling; if it vanishes, it is information gained during the dropout.

Also records, per dropout, the wind error and the wind std at onset and end for both filters.
Cells: geometry {straight, turn} x filter {normal, frozen} x pre {0, 45} x during {0, 90}; 64 flights.
Writes results/exp9b_frozen.json (run: python -u experiments/exp9b_frozen.py)."""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from probe.sim import Simulation
from probe.estimator import WindUKF, IV

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "results", "exp9b_frozen.json")
N = int(os.environ.get("PROBE_N_DISC", "64"))


class FrozenInDropout(WindUKF):
    """Schmidt consider-state update during dropouts: only the velocity rows of the gain are kept."""
    in_drop = None

    def _update(self, Z, z, Rm, mask=None):
        if self.in_drop is None or not self.in_drop.any() or mask is not None:
            return super()._update(Z, z, Rm, mask)
        X = self._X
        zm = np.einsum("s,nsi->ni", self.Wm, Z)
        dz = Z - zm[:, None, :]
        dx = X - self.x[:, None, :]
        S = np.einsum("s,nsi,nsj->nij", self.Wc, dz, dz) + Rm
        C = np.einsum("s,nsi,nsj->nij", self.Wc, dx, dz)
        K = np.swapaxes(np.linalg.solve(np.swapaxes(S, 1, 2), np.swapaxes(C, 1, 2)), 1, 2)
        keep = np.ones((self.N, self.n, 1))
        keep[self.in_drop] = 0.0
        keep[self.in_drop, IV] = 1.0
        K = K * keep
        innov = z - zm
        x_new = self.x + np.einsum("nij,nj->ni", K, innov)
        KC = np.einsum("nij,nkj->nik", K, C)
        P_new = self.P - KC - np.swapaxes(KC, 1, 2) + np.einsum("nij,njk,nlk->nil", K, S, K)
        nis = np.einsum("ni,ni->n", innov, np.linalg.solve(S, innov[..., None])[..., 0])
        self.x, self.P = x_new, 0.5 * (P_new + np.swapaxes(P_new, 1, 2))
        self._X = self._sigma_points()
        return nis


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
    if filt == "frozen":
        sim.est.__class__ = FrozenInDropout
        sim.est.in_drop = np.zeros(N, bool)
    fm = sim.floor
    fm.c[:] = 0; fm.r[:] = 1.0; fm.d[:] = 0
    fm.c[:, 0] = [15.0 if turn else 10.0, 0.0]; fm.r[:, 0] = 3.0; fm.d[:, 0] = 1.0
    om_pre, om_d = feasible_om(np.radians(A_pre)), feasible_om(np.radians(A_d))
    st = dict(werr0=np.full(N, np.nan), sw0=np.full(N, np.nan), first=np.ones(N, bool),
              werr_start=[], werr_end=[], sw_start=[], sw_end=[], drift_end=[])

    def cb(s, out):
        v = out["flow_valid"]
        if filt == "frozen":
            s.est.in_drop = ~v
        s.probe.command(A=np.where(v, np.radians(A_pre), np.radians(A_d)), omega=np.where(v, om_pre, om_d))
        start, end = out["starting"], out["ending"]
        if "w_err" in out:
            sw = np.sqrt(np.trace(out["Pw"], axis1=1, axis2=2) / 2) if np.ndim(out["Pw"]) == 3 else np.sqrt(out["Pw"])
            sel = start & st["first"]
            st["werr0"][sel] = out["w_err"][sel]; st["sw0"][sel] = sw[sel]
            for i in np.where(end & st["first"] & np.isfinite(st["werr0"]))[0]:
                st["werr_start"].append(float(st["werr0"][i])); st["werr_end"].append(float(out["w_err"][i]))
                st["sw_start"].append(float(st["sw0"][i])); st["sw_end"].append(float(sw[i]))
                st["drift_end"].append(float(out["drift_ending"][i]))
                st["first"][i] = False

    cb(sim, dict(flow_valid=np.ones(N, bool), starting=np.zeros(N, bool), ending=np.zeros(N, bool)))
    sim.run(40.0, callback=cb, keys=["t"])
    return dict(drift=sim.drift_total.tolist(), werr_start=st["werr_start"], werr_end=st["werr_end"],
                sw_start=st["sw_start"], sw_end=st["sw_end"], drift_end=st["drift_end"])


if __name__ == "__main__":
    res = json.load(open(OUT)) if os.path.exists(OUT) and len(sys.argv) > 1 and sys.argv[1] == "resume" else {}
    t0 = time.time()
    for geometry in ["straight", "turn"]:
        for filt in ["normal", "frozen"]:
            for A_pre in [0, 45]:
                for A_d in [0, 90]:
                    key = f"{geometry}/{filt}/pre{A_pre}/during{A_d}"
                    if key in res:
                        continue
                    r = run(geometry, filt, A_pre, A_d)
                    res[key] = r
                    print(f"{key:32s} drift {np.mean(r['drift']):.3f} m  wind err {np.mean(r['werr_start']):.3f}->{np.mean(r['werr_end']):.3f} m/s  "
                          f"wind std {np.mean(r['sw_start']):.3f}->{np.mean(r['sw_end']):.3f}  n={len(r['werr_end'])}  [{time.time() - t0:.0f}s]", flush=True)
                    json.dump(res, open(OUT, "w"))
    print("saved", OUT)
