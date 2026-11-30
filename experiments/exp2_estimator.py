"""WP3: Monte Carlo study of the UKF with and without heading dither.
Writes results/exp2_estimator.npz and results/exp2_summary.json
(run: python experiments/exp2_estimator.py [quick])."""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from scipy.signal import welch
from probe.sim import Simulation
from probe.information import fisher_information, direction_var_from_wind_cov
from probe.mathutil import wrap_angle

QUICK = len(sys.argv) > 1 and sys.argv[1] == "quick"
ONLY_B = len(sys.argv) > 1 and sys.argv[1] == "only_b"
N = 48 if QUICK else 200
SKIP_B = len(sys.argv) > 1 and sys.argv[1] == "skip_b"
T = 30.0
OUTD = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUTD, exist_ok=True)
arrays = {}
summary = {}
t_start = time.time()
if ONLY_B or SKIP_B:
    # merge with previous results: refresh only the requested sections
    _prev = os.path.join(OUTD, "exp2_summary.json")
    summary = json.load(open(_prev)) if os.path.exists(_prev) else {}
    _prevz = os.path.join(OUTD, "exp2_estimator.npz")
    if os.path.exists(_prevz):
        arrays = {k: v for k, v in np.load(_prevz).items()}


def corridor_sim(N, seed, sigma_g, mean_speed=1.5, tau_w=4.0, k_true=None, step=None, sp_over=None, est_kwargs=None):
    from probe.params import SensorParams
    sp = SensorParams()
    if sp_over:
        for kk, vv in sp_over.items():
            setattr(sp, kk, vv)
    wk = dict(mean_speed=mean_speed, mean_dir="random", sigma_g=sigma_g, tau_w=tau_w)
    if step is not None:
        wk.update(step_time=step[0], step_angle=step[1])
    sim = Simulation(N, seed=seed, sp=sp, wind_kwargs=wk, floor_kwargs=dict(n_patches=(0, 0)),
                     k_true=k_true, est_kwargs=est_kwargs)
    wps = np.zeros((N, 2, 2)); wps[:, 1, 0] = 40.0
    sim.reset(waypoints=wps)
    return sim


def summarise(logs, sim, every=10):
    """Population statistics every `every` ticks."""
    sl = slice(every - 1, None, every)
    e = logs["w_err"][sl]
    d = logs["dir_err"][sl]
    Pw = logs["Pw"][sl]
    out = dict(
        t=logs["t"][sl],
        w_err_med=np.median(e, axis=1), w_err_q25=np.percentile(e, 25, axis=1), w_err_q75=np.percentile(e, 75, axis=1),
        w_err_rms=np.sqrt(np.mean(e ** 2, axis=1)),
        dir_rms_deg=np.degrees(np.sqrt(np.mean(d ** 2, axis=1))),
        dir_med_deg=np.degrees(np.median(np.abs(d), axis=1)),
        sqrtPw_med=np.sqrt(np.median(Pw, axis=1)),
        nees_w=np.mean(e ** 2 / Pw, axis=1),
        b_err_med=np.median(np.linalg.norm(logs["b_hat"][sl] - logs["b_true"][sl], axis=2), axis=1),
        k_err_med=np.median(np.abs(logs["k_hat"][sl][:, :, 0] - sim.body.k[None, :, 0]), axis=1),
        v_err_med=np.median(logs["v_err"][sl], axis=1),
        yaw_dev_rms_deg=np.degrees(np.sqrt(np.mean(logs["yaw_dev"][sl] ** 2, axis=1))),
        flow_valid=np.mean(logs["flow_valid"][sl], axis=1),
        path_err_rms=np.sqrt(np.mean(logs["pos_err_true"][sl] ** 2, axis=1)),
    )
    # convergence time: first time the population direction RMS stays below 10 deg
    below = out["dir_rms_deg"] < 10.0
    tc = np.nan
    for i in range(len(below)):
        if below[i:].all():
            tc = float(out["t"][i]); break
    out["t_conv_dir10"] = tc
    # per-env time to |w err| < 0.3 m/s (held for 1 s)
    hold = int(1.0 / (sim.dt * every))
    ok = e < 0.3
    per_env = np.full(e.shape[1], np.nan)
    for j in range(e.shape[1]):
        for i in range(ok.shape[0] - hold):
            if ok[i:i + hold, j].all():
                per_env[j] = out["t"][i]; break
    out["t_conv_env_med"] = float(np.nanmedian(per_env))
    out["t_conv_env_frac"] = float(np.mean(np.isfinite(per_env)))
    return out


def store(name, d):
    for kk, vv in d.items():
        if isinstance(vv, np.ndarray):
            arrays[f"{name}/{kk}"] = vv
    summary[name] = {kk: (float(vv) if np.isscalar(vv) else None) for kk, vv in d.items() if not isinstance(vv, np.ndarray)}
    summary[name].update({kk + "_final": float(vv[-1]) for kk, vv in d.items() if isinstance(vv, np.ndarray) and vv.ndim == 1 and kk != "t"})


# ----------------------------------------------------------------- (a) convergence, passive vs dither
probes = [] if ONLY_B else [("passive", 0.0, 0.5, 0.0), ("dither15", 15, 0.5, 0.0), ("dither30", 30, 0.5, 0.0), ("dither60", 60, 0.5, 0.0),
          ("dither90", 90, 0.4, 0.0), ("dither30+lat", 30, 0.5, 0.25)]
for regime, sg in [("steady", 0.1), ("gusty", 0.4)]:
    for name, Adeg, f, dv in probes:
        sim = corridor_sim(N, seed=11, sigma_g=sg)
        logs = sim.run(T, A=np.radians(Adeg), omega=2 * np.pi * f, dv=dv)
        d = summarise(logs, sim)
        key = f"conv/{regime}/{name}"
        store(key, d)
        print(f"{key:28s} t_conv(dir<10deg) {d['t_conv_dir10']}  |w|err final {d['w_err_med'][-1]:.3f}  dir final {d['dir_rms_deg'][-1]:.1f}  "
              f"NEES_w {d['nees_w'][-1]:.2f}  flow {d['flow_valid'].mean():.3f}  path {d['path_err_rms'].mean():.3f}  [{time.time() - t_start:.0f}s]")

# ----------------------------------------------------------------- (b) direction error vs amplitude, Monte Carlo vs CRLB
A_list = [] if SKIP_B else [(10, 0.5), (20, 0.5), (30, 0.5), (45, 0.5), (60, 0.5), (90, 0.4), (120, 0.35)]
t_eval = [2.0, 3.0, 5.0]
mc = dict(A_deg=[], f_hz=[], dir_rms_mc=[], dir_rms_crlb=[], w_rms_mc=[], w_rms_crlb=[], nees_w=[])
prior_var = np.array([4.0, 4.0, 0.04, 0.04, 0.03 ** 2, 0.03 ** 2, 1e-4, 1e-4])
from probe.params import SensorParams as _SP
sa, sf = _SP().acc_noise, _SP().flow_noise
for Adeg, f in A_list:
    sim = corridor_sim(N, seed=21, sigma_g=0.05)
    logs = sim.run(max(t_eval) + 0.05, A=np.radians(Adeg), omega=2 * np.pi * f)
    row_mc, row_cr, row_wm, row_wc, row_n = [], [], [], [], []
    for te in t_eval:
        i = int(te / sim.dt) - 1
        d = logs["dir_err"][i]
        row_mc.append(float(np.degrees(np.sqrt(np.mean(d ** 2)))))
        row_wm.append(float(np.sqrt(np.mean(logs["w_err"][i] ** 2))))
        row_n.append(float(np.mean(logs["w_err"][i] ** 2 / logs["Pw"][i])))
        # CRLB on the realised trajectory of a subset of envs (first 20)
        crl, crw = [], []
        for j in range(min(20, N)):
            psi = logs["yaw_true"][:i + 1, j]
            v_b = logs["v_b"][:i + 1, j]
            om = logs["yaw_rate"][:i + 1, j]
            w = logs["w_true"][i, j]
            F = fisher_information(psi, v_b, om, sim.body.k[j, :2], w, logs["b_true"][i, j], sim.sens.lever[j], sa, sf)
            C = np.linalg.pinv(F + np.diag(1 / prior_var))
            crl.append(direction_var_from_wind_cov(C[:2, :2], w))
            crw.append(0.5 * (C[0, 0] + C[1, 1]))
        row_cr.append(float(np.degrees(np.sqrt(np.mean(crl)))))
        row_wc.append(float(np.sqrt(np.mean(crw))))
    from probe.information import rho_from_headings as _rho
    rho_real = float(np.mean([_rho(logs["yaw_true"][:int(2.0 / sim.dt), j] - logs["course"][:int(2.0 / sim.dt), j]) for j in range(min(20, N))]))
    wmag_mean = float(np.mean(np.linalg.norm(logs["w_true"][int(2.0 / sim.dt) - 1], axis=1)))
    var_dir = np.mean(logs["dir_err"][int(2.0 / sim.dt) - 1] ** 2)
    sig_eff = float(np.sqrt(var_dir * 200 * 0.3 ** 2 * max(1 - rho_real ** 2, 1e-6) * wmag_mean ** 2))
    mc.setdefault("rho_realised", []).append(rho_real); mc.setdefault("sigma_eff_fit", []).append(sig_eff)
    mc["A_deg"].append(Adeg); mc["f_hz"].append(f)
    mc["dir_rms_mc"].append(row_mc); mc["dir_rms_crlb"].append(row_cr)
    mc["w_rms_mc"].append(row_wm); mc["w_rms_crlb"].append(row_wc); mc["nees_w"].append(row_n)
    print(f"A={Adeg:4d} f={f}: dir RMS MC {row_mc} CRLB {row_cr}   |w| MC {row_wm} CRLB {row_wc}  [{time.time() - t_start:.0f}s]")
mc["t_eval"] = t_eval
if not SKIP_B:
    summary["mc_vs_crlb"] = mc

if ONLY_B:
    np.savez_compressed(os.path.join(OUTD, "exp2_estimator.npz"), **arrays)
    json.dump(summary, open(os.path.join(OUTD, "exp2_summary.json"), "w"), indent=1, default=float)
    print("saved (only_b)"); raise SystemExit
# ----------------------------------------------------------------- (c) accelerometer spectrum under dither
for name, Adeg in [("passive", 0.0), ("dither30", 30.0)]:
    sim = corridor_sim(4, seed=31, sigma_g=0.05, mean_speed=1.5)
    sim.wind.dir[:] = np.radians(50.0)   # fixed wind direction relative to the corridor (course 0)
    sim.reset(waypoints=sim.wps)
    sim.wind.dir[:] = np.radians(50.0)
    logs = sim.run(60.0, A=np.radians(Adeg), omega=2 * np.pi * 0.5)
    acc = logs["acc"][:, 0, :2]
    fr, Pxx = welch(acc[:, 0] - acc[:, 0].mean(), fs=100.0, nperseg=2048)
    fr, Pyy = welch(acc[:, 1] - acc[:, 1].mean(), fs=100.0, nperseg=2048)
    arrays[f"spec/{name}/f"] = fr
    arrays[f"spec/{name}/Pxx"] = Pxx
    arrays[f"spec/{name}/Pyy"] = Pyy
    arrays[f"spec/{name}/acc_t"] = acc[:2000]
    arrays[f"spec/{name}/yaw_t"] = logs["yaw_true"][:2000, 0]
    # demodulated (lock-in) estimate of the wind from acc alone over 4 s windows
    arrays[f"spec/{name}/time"] = logs["t"]
    print(f"spectrum {name} done [{time.time() - t_start:.0f}s]")

# ----------------------------------------------------------------- (d) wind direction step (fan swing)
for name, Adeg, f in [("passive", 0.0, 0.5), ("dither30", 30.0, 0.5), ("dither90", 90.0, 0.4)]:
    sim = corridor_sim(N, seed=41, sigma_g=0.1, step=(15.0, np.radians(90.0)))
    logs = sim.run(T, A=np.radians(Adeg), omega=2 * np.pi * f)
    d = summarise(logs, sim)
    store(f"step/{name}", d)
    # re-convergence time after the step: first time dir RMS < 10 deg after t=15
    tt = d["t"]; dr = d["dir_rms_deg"]
    after = tt > 15.0
    idx = np.where(after & (dr < 10.0))[0]
    trc = float(tt[idx[0]] - 15.0) if len(idx) else np.nan
    summary[f"step/{name}"]["t_reconverge"] = trc
    print(f"step {name}: re-convergence {trc} s; dir RMS at 16/18/20 s: {dr[np.searchsorted(tt, 16)]:.1f}/{dr[np.searchsorted(tt, 18)]:.1f}/{dr[np.searchsorted(tt, 20)]:.1f}  [{time.time() - t_start:.0f}s]")

# ----------------------------------------------------------------- (e) drag drift and the lateral probe
def k_ramp(sim, out):
    frac = min(sim.t / 30.0, 1.0)
    sim.body.k[:, :2] = 0.30 * (1.0 - 0.25 * frac)

for name, dv in [("dither30", 0.0), ("dither30+lat", 0.25)]:
    sim = corridor_sim(N, seed=51, sigma_g=0.1, est_kwargs=dict(k_rw=4e-3))
    logs = sim.run(T, A=np.radians(30), omega=2 * np.pi * 0.5, dv=dv, callback=k_ramp)
    k_true_t = 0.30 * (1.0 - 0.25 * np.minimum(logs["t"] / 30.0, 1.0))
    kerr = np.abs(logs["k_hat"][:, :, 0] - k_true_t[:, None])
    sl = slice(9, None, 10)
    arrays[f"kdrift/{name}/t"] = logs["t"][sl]
    arrays[f"kdrift/{name}/k_err_med"] = np.median(kerr[sl], axis=1)
    arrays[f"kdrift/{name}/k_err_q75"] = np.percentile(kerr[sl], 75, axis=1)
    arrays[f"kdrift/{name}/w_err_med"] = np.median(logs["w_err"][sl], axis=1)
    arrays[f"kdrift/{name}/sqrtPk_med"] = np.sqrt(np.median(logs["Pk"][sl], axis=1))
    summary[f"kdrift/{name}"] = dict(k_err_final=float(np.median(kerr[-1])), w_err_final=float(np.median(logs["w_err"][-1])))
    print(f"kdrift {name}: k err final {np.median(kerr[-1]):.4f}  w err final {np.median(logs['w_err'][-1]):.3f}  [{time.time() - t_start:.0f}s]")

# ----------------------------------------------------------------- (f) sensitivity to acc noise and k
sens = {}
for sa_ in [0.3, 0.8]:
    for k_ in [0.15, 0.30, 0.50]:
        for name, Adeg in [("passive", 0.0), ("dither30", 30.0)]:
            sim = corridor_sim(N // 2, seed=61, sigma_g=0.1, k_true=(k_, k_, 0.0), sp_over=dict(acc_noise=sa_))
            logs = sim.run(15.0, A=np.radians(Adeg), omega=2 * np.pi * 0.5)
            i5 = int(5.0 / sim.dt) - 1
            key = f"sa{sa_}_k{k_}_{name}"
            sens[key] = dict(dir_rms_5s=float(np.degrees(np.sqrt(np.mean(logs["dir_err"][i5] ** 2)))),
                             w_err_med_5s=float(np.median(logs["w_err"][i5])),
                             dir_rms_15s=float(np.degrees(np.sqrt(np.mean(logs["dir_err"][-1] ** 2)))),
                             w_err_med_15s=float(np.median(logs["w_err"][-1])))
            print(f"sens {key:26s} dir@5s {sens[key]['dir_rms_5s']:6.1f}  |w|@5s {sens[key]['w_err_med_5s']:.3f}  dir@15s {sens[key]['dir_rms_15s']:6.1f}  [{time.time() - t_start:.0f}s]")
summary["sensitivity"] = sens

np.savez_compressed(os.path.join(OUTD, "exp2_estimator.npz"), **arrays)
json.dump(summary, open(os.path.join(OUTD, "exp2_summary.json"), "w"), indent=1, default=float)
print("saved; total", time.time() - t_start, "s")
