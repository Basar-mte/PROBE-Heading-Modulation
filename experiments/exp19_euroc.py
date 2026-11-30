"""Replay of the laws on real flight data: EuRoC MAV (Burri et al., IJRR 2016; doi:10.3929/ethz-b-000690084).
Real IMU (ADIS16448, 200 Hz) and ground truth (Vicon-based state estimate of the IMU frame: pose, velocity, IMU biases).
The vehicle is a hexacopter of about 1.5 kg flown indoors (no wind), with incidental heading changes; nothing is
commanded here. The tests concern the structure of the laws on real sensor errors, not the nano-quadrotor's constants.

  (A) drag model: body-plane specific force against body-plane velocity, f = -k v + c (per axis), on all airborne data
  (B) information law: per window, least-squares wind and bias from y = f + k v = k R(psi)^T w + b + n with true w = 0;
      the scatter of the wind estimate across windows against the heading statistic 1/(1 - rho^2) (Proposition 1)
  (C) carouselling law: open-loop dead reckoning on the real accelerometer through synthetic dropouts (bias calibrated at
      take-off, attitude from ground truth); squared horizontal drift against the squared ramp-weighted mean resultant
      rho_d^2 of the headings flown (eq. carousel)
  (D) recovery: correction from the velocity error at reacquisition, dp - (T/2) dv (Proposition 2 with a constant
      body-fixed error); residual against the balance |mu| of the heading phasor about the dropout's midpoint
Reads data/euroc/<seq>/{imu0.csv, groundtruth.csv} (experiments/euroc_fetch.py, or the extracted EuRoC zips).
Writes results/exp19_euroc.json."""
import os, sys, glob, json
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data", "euroc")
G = 9.81


def quat_to_R(q):
    """q = (w, x, y, z) -> rotation matrices (n, 3, 3), sensor to reference frame."""
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


def find_files(seq_dir):
    imu = glob.glob(os.path.join(seq_dir, "**", "imu0*.csv"), recursive=True) + glob.glob(os.path.join(seq_dir, "**", "imu0", "data.csv"), recursive=True)
    gt = glob.glob(os.path.join(seq_dir, "**", "groundtruth.csv"), recursive=True) + glob.glob(os.path.join(seq_dir, "**", "state_groundtruth_estimate0", "data.csv"), recursive=True)
    return (imu[0] if imu else None), (gt[0] if gt else None)


def load(seq_dir):
    fi, fg = find_files(seq_dir)
    if not fi or not fg:
        return None
    imu = np.loadtxt(fi, delimiter=",", comments="#")
    gt = np.loadtxt(fg, delimiter=",", comments="#")
    t = imu[:, 0] * 1e-9
    tg = gt[:, 0] * 1e-9
    keep = (t >= tg[0]) & (t <= tg[-1])
    t, w, a = t[keep], imu[keep, 1:4], imu[keep, 4:7]
    ip = lambda col: np.stack([np.interp(t, tg, gt[:, c]) for c in col], -1)
    p, v, ba = ip([1, 2, 3]), ip([8, 9, 10]), ip([14, 15, 16])
    q = ip([4, 5, 6, 7])
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return dict(t=t - t[0], w=w, a=a, p=p, v=v, ba=ba, R=quat_to_R(q))


def body_plane(d):
    """Thrust axis from the mean specific force; orthonormal body-plane basis (e1, e2) in the sensor frame; heading."""
    f = d["a"] - d["ba"]
    tS = f.mean(0); tS /= np.linalg.norm(tS)
    x = np.array([1.0, 0, 0]); e1 = x - x.dot(tS) * tS; e1 /= np.linalg.norm(e1)
    e2 = np.cross(tS, e1)
    E = np.stack([e1, e2])                                   # (2, 3)
    vS = np.einsum("nji,nj->ni", d["R"], d["v"])             # R^T v
    e1R = np.einsum("nij,j->ni", d["R"], e1)
    psi = np.unwrap(np.arctan2(e1R[:, 1], e1R[:, 0]))
    return f @ E.T, vS @ E.T, psi, tS


def binfit(x2, y, nb=6, min_n=5):
    """Least-squares line through quantile-binned means of y against x2; returns c0, c1, binned R^2 and the bins."""
    qb = np.quantile(x2, np.linspace(0, 1, nb + 1))
    bx, by = [], []
    for a_, b_ in zip(qb[:-1], qb[1:]):
        sel = (x2 >= a_) & (x2 <= b_)
        if sel.sum() >= min_n:
            bx.append(float(np.mean(x2[sel]))); by.append(float(np.mean(y[sel])))
    if len(bx) < 3:
        return dict(c0=float("nan"), c1=float("nan"), R2_binned=float("nan"), bins=dict(rho_d2=bx, y=by))
    c1, c0 = np.polyfit(bx, by, 1)
    pr = c0 + c1 * np.array(bx); by_ = np.array(by)
    return dict(c0=float(c0), c1=float(c1), R2_binned=float(1 - np.sum((by_ - pr) ** 2) / np.sum((by_ - by_.mean()) ** 2)),
                bins=dict(rho_d2=bx, y=by))


def airborne(d):
    z = d["p"][:, 2]
    return z > np.percentile(z, 5) + 0.25


if __name__ == "__main__":
    seqs = sorted(s for s in glob.glob(os.path.join(DATA, "*")) if os.path.isdir(s))
    data = {}
    for s in seqs:
        d = load(s)
        if d is not None:
            data[os.path.basename(s)] = d
    if not data:
        raise SystemExit(f"no EuRoC sequences found under {DATA}")
    print("sequences:", {k: f"{v['t'][-1]:.0f}s" for k, v in data.items()})
    out = {"sequences": {}}

    # ---------------- (A) drag model
    Fs, Vs = [], []
    per = {}
    for name, d in data.items():
        f2, v2, psi, tS = body_plane(d)
        m = airborne(d)
        d.update(f2=f2, v2=v2, psi=psi, air=m)
        Fs.append(f2[m]); Vs.append(v2[m])
    F, V = np.concatenate(Fs), np.concatenate(Vs)
    drag = {}
    for i, ax in enumerate("xy"):
        X = np.c_[-V[:, i], np.ones(len(V))]
        coef, *_ = np.linalg.lstsq(X, F[:, i], rcond=None)
        res = F[:, i] - X @ coef
        r2 = 1 - res.var() / F[:, i].var()
        res100 = (res[: len(res) // 2 * 2].reshape(-1, 2)).mean(1)   # 100 Hz averaging
        drag[ax] = dict(k=float(coef[0]), c=float(coef[1]), R2=float(r2), sigma_200Hz=float(res.std()), sigma_100Hz=float(res100.std()))
    for i, ax in enumerate("xy"):
        qb = np.quantile(V[:, i], np.linspace(0.02, 0.98, 13))
        bx_, by_ = [], []
        for a_, b_ in zip(qb[:-1], qb[1:]):
            sel = (V[:, i] >= a_) & (V[:, i] < b_)
            bx_.append(float(V[sel, i].mean())); by_.append(float(F[sel, i].mean()))
        bx_, by_ = np.array(bx_), np.array(by_)
        pr = -drag[ax]["k"] * bx_ + drag[ax]["c"]
        drag[ax]["R2_binned"] = float(1 - np.sum((by_ - pr) ** 2) / np.sum((by_ - by_.mean()) ** 2))
        drag[ax]["bins"] = dict(v=bx_.tolist(), f=by_.tolist())
    out["drag"] = drag
    # ground-truth accelerometer bias in the body plane (the body-fixed error of the uncalibrated test)
    bmag = []
    for name, d in data.items():
        f2, v2, psi, tS = body_plane(d)
        x = np.array([1.0, 0, 0]); e1 = x - x.dot(tS) * tS; e1 /= np.linalg.norm(e1); e2 = np.cross(tS, e1)
        bp = d["ba"][d["air"]] @ np.stack([e1, e2]).T
        bmag.append(float(np.sqrt(np.mean(np.sum(bp ** 2, 1)))))
    out["bias_body_plane_rms"] = bmag
    k = np.array([drag["x"]["k"], drag["y"]["k"]])
    print("drag:", drag)

    # ---------------- (B) information law on windows (true wind = 0)
    Tw, stride = 4.0, 1.0
    rows = []
    for name, d in data.items():
        t, f2, v2, psi, m = d["t"], d["f2"], d["v2"], d["psi"], d["air"]
        y = f2 + k * v2                                       # = k R^T w + b + n, with w = 0
        dt = np.median(np.diff(t))
        n = int(round(Tw / dt))
        for i0 in range(0, len(t) - n, int(round(stride / dt))):
            sl = slice(i0, i0 + n)
            if not m[sl].all():
                continue
            ps = psi[sl]
            c, s = np.cos(ps), np.sin(ps)
            # regressor: y_body = k * R(psi)^T w + b
            H = np.zeros((2 * n, 4))
            H[0::2, 0], H[0::2, 1] = k[0] * c, k[0] * s
            H[1::2, 0], H[1::2, 1] = -k[1] * s, k[1] * c
            H[0::2, 2] = 1; H[1::2, 3] = 1
            th, *_ = np.linalg.lstsq(H, y[sl].reshape(-1), rcond=None)
            rho = abs(np.mean(np.exp(1j * ps)))
            rows.append(dict(seq=name, rho=float(rho), w=th[:2].tolist(), N=n))
    rho = np.array([r["rho"] for r in rows]); W = np.array([r["w"] for r in rows])
    # residual noise level and its integrated autocorrelation (coloured vibration noise)
    allres = []
    for name, d in data.items():
        m = d["air"]
        y = d["f2"][m] + k * d["v2"][m]
        allres.append(y - y.mean(0))
    R0 = np.concatenate(allres)
    sig2 = R0.var(0).mean()
    ac = np.array([np.mean([np.corrcoef(r[:-L, i], r[L:, i])[0, 1] for r in allres for i in (0, 1)]) for L in range(1, 60)])
    tau_int = 1 + 2 * np.sum(ac[ac > 0.02])
    bins = np.quantile(1 / (1 - rho ** 2), np.linspace(0, 1, 7))
    info = []
    for a_, b_ in zip(bins[:-1], bins[1:]):
        sel = (1 / (1 - rho ** 2) >= a_) & (1 / (1 - rho ** 2) <= b_)
        if sel.sum() < 5:
            continue
        x = float(np.mean(1 / (1 - rho[sel] ** 2)))
        emp = float(np.mean(np.sum(W[sel] ** 2, 1) / 2))                  # per-component mean square of the estimate
        N = rows[0]["N"]
        pred = float(sig2 * tau_int / (N * np.mean(k ** 2)) * x)
        info.append(dict(inv_one_minus_rho2=x, empirical=emp, predicted=pred, n=int(sel.sum())))
    xs = np.log([r["inv_one_minus_rho2"] for r in info]); ys = np.log([r["empirical"] for r in info])
    slope = float(np.polyfit(xs, ys, 1)[0]) if len(info) > 2 else float("nan")
    per_flight_info = {}
    for name in data:
        sel_rows = [r for r in rows if r["seq"] == name]
        if len(sel_rows) < 15:
            continue
        xf = np.array([1 / (1 - r["rho"] ** 2) for r in sel_rows]); yf = np.array([np.sum(np.square(r["w"])) / 2 for r in sel_rows])
        qf = np.quantile(xf, np.linspace(0, 1, 7)); bxf, byf = [], []
        for a_, b_ in zip(qf[:-1], qf[1:]):
            sel = (xf >= a_) & (xf <= b_)
            if sel.sum() >= 5:
                bxf.append(float(xf[sel].mean())); byf.append(float(yf[sel].mean()))
        per_flight_info[name] = dict(windows=len(sel_rows), x_max=float(xf.max()), x_median=float(np.median(xf)),
                                     loglog_slope=float(np.polyfit(np.log(bxf), np.log(byf), 1)[0]) if len(bxf) > 2 else float("nan"))
    print("information law per flight:", per_flight_info)
    out["information"] = dict(windows=len(rows), T=Tw, sigma2=float(sig2), tau_int=float(tau_int), bins=info, loglog_slope=slope,
                              per_flight=per_flight_info, per_window=[dict(rho=r["rho"], w2=float(np.sum(np.square(r["w"])) / 2), seq=r["seq"]) for r in rows])
    print("information law: slope of log var vs log 1/(1-rho^2):", slope, info)

    # ---------------- (C, D) open-loop dead reckoning through synthetic dropouts
    out["carousel"] = {}
    for variant in ("raw", "calibrated"):
      car = {}
      for T in (2.0, 4.0, 6.0, 8.0):
        recs = []
        for name, d in data.items():
            t, a, R, v, p, m = d["t"], d["a"], d["R"], d["v"], d["p"], d["air"]
            dt = np.median(np.diff(t))
            i_air = np.where(m)[0]
            if len(i_air) == 0:
                continue
            # raw: the accelerometer's own (real) bias is the body-fixed error; calibrated: bias known at take-off, then held
            b0 = np.zeros(3) if variant == "raw" else d["ba"][i_air[0]: i_air[0] + int(5 / dt)].mean(0)
            aw = np.einsum("nij,nj->ni", R, a - b0) - np.array([0, 0, G])       # world acceleration from the real IMU
            n = int(round(T / dt))
            for i0 in range(i_air[0], len(t) - n, int(round(max(T / 4, 0.25) / dt))):
                sl = slice(i0, i0 + n + 1)
                if not m[sl].all():
                    continue
                acc = aw[sl, :2]
                vv = v[i0, :2] + np.concatenate([np.zeros((1, 2)), np.cumsum((acc[1:] + acc[:-1]) / 2 * dt, 0)])
                pp = p[i0, :2] + np.concatenate([np.zeros((1, 2)), np.cumsum((vv[1:] + vv[:-1]) / 2 * dt, 0)])
                dp = pp[-1] - p[i0 + n, :2]
                dv = vv[-1] - v[i0 + n, :2]
                ps = d["psi"][sl]
                tt = t[sl] - t[i0]
                u = np.exp(1j * ps)
                m1 = np.trapezoid(u, tt); m2 = np.trapezoid((T - tt) * u, tt); mu = m2 - T / 2 * m1
                rho_d = abs(m2) / (T * T / 2)
                corr = dp - T / 2 * dv
                recs.append(dict(seq=name, rho_d=float(rho_d), dp2=float(dp @ dp), corr2=float(corr @ corr),
                                 mu_n=float(abs(mu) / (T * T / 4)), rho=float(abs(np.mean(u)))))
        rd = np.array([r["rho_d"] for r in recs]); dp2 = np.array([r["dp2"] for r in recs]); c2 = np.array([r["corr2"] for r in recs])
        mun = np.array([r["mu_n"] for r in recs])
        # carouselling law: E|dp|^2 = c0 + c1 rho_d^2, fitted on binned means (quantile bins of rho_d^2)
        qb = np.quantile(rd ** 2, np.linspace(0, 1, 7))
        bx, by, bc = [], [], []
        for a_, b_ in zip(qb[:-1], qb[1:]):
            sel = (rd ** 2 >= a_) & (rd ** 2 <= b_)
            if sel.sum() >= 5:
                bx.append(float(np.mean(rd[sel] ** 2))); by.append(float(np.mean(dp2[sel]))); bc.append(float(np.mean(c2[sel])))
        c1, c0 = np.polyfit(bx, by, 1) if len(bx) > 2 else (np.nan, np.nan)
        pred = c0 + c1 * np.array(bx)
        r2 = 1 - np.sum((np.array(by) - pred) ** 2) / np.sum((np.array(by) - np.mean(by)) ** 2) if len(bx) > 2 else np.nan
        # recovery: share of the squared drift removed by the correction, balanced vs unbalanced headings
        med = np.median(mun)
        rec = dict(removed_all=float(1 - c2.mean() / dp2.mean()),
                   removed_balanced=float(1 - c2[mun <= med].mean() / dp2[mun <= med].mean()),
                   removed_unbalanced=float(1 - c2[mun > med].mean() / dp2[mun > med].mean()),
                   corr_spearman_mu_vs_residual_share=float(np.corrcoef(np.argsort(np.argsort(mun)), np.argsort(np.argsort(c2 / np.maximum(dp2, 1e-12))))[0, 1]))
        # The law's slope c1 = (T^2/2)^2 |beta|^2 is specific to each flight's bias, so pooling flights with different
        # biases mixes slopes. Per flight: c0, c1 and the |beta| implied (i) by the slope and (ii) by the drift at a held
        # heading (rho_d = 1, i.e. c0 + c1). Pooled: squared drift divided by each flight's (|beta_gt| T^2/2)^2, whose
        # slope against rho_d^2 the law predicts to be 1 with no free parameter. The calibrated variant is divided by the
        # same (raw) scale, so its slope is the share of the carouselled term that calibration leaves.
        bgt = dict(zip(data.keys(), bmag))
        seqn = np.array([r["seq"] for r in recs])
        scale = np.array([(bgt[q] * T * T / 2) ** 2 for q in seqn])
        norm = binfit(rd ** 2, dp2 / scale)
        dpn, c2n = dp2 / scale, c2 / scale
        rec_norm = dict(removed_balanced=float(1 - c2n[mun <= med].mean() / dpn[mun <= med].mean()),
                        removed_unbalanced=float(1 - c2n[mun > med].mean() / dpn[mun > med].mean()),
                        removed_all=float(1 - c2n.mean() / dpn.mean()))
        per_flight = {}
        for q in bgt:
            sel = seqn == q
            if sel.sum() < 15:
                continue
            f = binfit(rd[sel] ** 2, dp2[sel])
            hold = f["c0"] + f["c1"]
            mq = np.median(mun[sel]); bal = sel & (mun <= mq); unb = sel & (mun > mq)
            f.update(n=int(sel.sum()), rho_d_min=float(rd[sel].min()), beta_gt=float(bgt[q]),
                     implied_beta=float(np.sqrt(max(f["c1"], 0)) / (T * T / 2)) if np.isfinite(f["c1"]) else float("nan"),
                     implied_beta_hold=float(np.sqrt(max(hold, 0)) / (T * T / 2)) if np.isfinite(hold) else float("nan"),
                     removed_balanced=float(1 - c2[bal].mean() / dp2[bal].mean()),
                     removed_unbalanced=float(1 - c2[unb].mean() / dp2[unb].mean()))
            per_flight[q] = f
        print(f"  {variant} T={T}: normalised slope {norm['c1']:.3f} c0 {norm['c0']:.3f} R2 {norm['R2_binned']:.3f}; recovery {rec_norm}")
        for q, f in per_flight.items():
            print(f"    {q}: n={f['n']} rho_d>={f['rho_d_min']:.2f} R2={f['R2_binned']:.2f} beta slope {f['implied_beta']:.3f} hold {f['implied_beta_hold']:.3f} gt {f['beta_gt']:.3f}")
        car[str(T)] = dict(n=len(recs), c0=float(c0), c1=float(c1), R2_binned=float(r2), bins=dict(rho_d2=bx, dp2=by, corr2=bc),
                           normalised=norm, recovery_normalised=rec_norm, per_flight=per_flight,
                           carouselled_share=float(c1 / (c0 + c1)) if np.isfinite(c1) else float("nan"), recovery=rec,
                           rho_d_range=[float(rd.min()), float(rd.max())], windows=recs,
                           implied_beta=float(np.sqrt(max(c1, 0)) / (T * T / 2)) if np.isfinite(c1) else float('nan'))
        print(f"{variant} T={T}: n={len(recs)} c0={c0:.4f} c1={c1:.4f} R2={r2:.3f} recovery {rec}")
      out["carousel"][variant] = car
    out["sequences"] = {k: dict(duration=float(v["t"][-1]), airborne_frac=float(v["air"].mean()),
                                heading_range_deg=float(np.degrees(np.ptp(v["psi"][v["air"]])))) for k, v in data.items()}
    json.dump(out, open(os.path.join(ROOT, "results", "exp19_euroc.json"), "w"), indent=1)
    print("wrote results/exp19_euroc.json")
