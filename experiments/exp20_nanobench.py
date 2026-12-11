"""Real nano-quadrotor flight data: NanoBench (Ullah & Baca 2026, arXiv:2603.09908; github.com/syediu/nanobench at commit
934a1ab, BSD-3-Clause). A Crazyflie 2.1 flown indoors (still air) under Vicon, at a measured 40.85 g (stock 27 g plus
retroreflective markers and the wireless-charging deck). Per flight the dataset gives the Vicon pose and velocity and the
onboard IMU (specific force in g, body frame), resampled onto a 100 Hz Vicon time base.

The heading is HELD in every flight: it wanders 4-22 deg (one flight has a single ~60 deg step), so 1/(1 - rho^2) of a
4 s window is at least 27 and about 4,000 at the median. The two heading laws (information law, carouselling slope)
cannot be tested on these data; EuRoC (exp19) stays their test. What the data can do:
  (A) measure the nano-quadrotor's own constants: the drag-to-mass coefficient k (body-plane specific force against
      body-plane velocity, one intercept per flight) and the in-band accelerometer noise sigma. The logged IMU is
      low-pass filtered by the firmware and partly interpolated (a radio-limited log block), so the per-sample residual
      understates the noise; sigma is reported as the equivalent white 100 Hz sigma from batch means.
  (B) the body-fixed error |beta| per flight (accelerometer bias plus the IMU's mounting tilt, as in the simulator's
      acc_bias0): the drag-fit intercept and the kinematic mean of f - R^T (a + g e3).
  (C) the recovery law at a held course: a held heading is balanced (m~ = 0), so the correction dp - (T/2) dv should
      remove the drift of the constant body-fixed error (Corollary 1), leaving the white-noise floor q T^3 / 12 per axis
      (Proposition 2). Open-loop dead reckoning of the real accelerometer with the Vicon attitude, through synthetic
      dropouts, uncalibrated and calibrated at take-off, as in exp19.
  (D) the information law in the near-singular regime, for the record only.

Data quality, handled here and reported in the json:
  - 20 of the 107 CSV files are byte-identical copies of other repetitions; duplicates are dropped by MD5.
  - The roll/pitch/yaw columns are in radians, not degrees as the README states; only the quaternion is used.
  - Several flights' IMU streams do not correlate with Vicon at any lag (sync gate: peak correlation of the world-frame
    acceleration, all three axes, at least SYNC_MIN_CC within +-0.2 s); they are dropped.
  - The residual IMU-to-Vicon lag of the other flights is estimated by cross-correlation and removed.
  - Body-plane gate: where the motion has enough body-plane signal, the accelerometer's body-plane channels must agree
    with the motion-capture specific force (correlation >= PLANE_MIN_CC on both axes after 1 s smoothing); the same
    gate is applied to the IDSIA data in exp21.
Reads data/nanobench/datasets/dataset/*.csv (git clone https://github.com/syediu/nanobench data/nanobench).
Writes results/exp20_nanobench.json."""
import os, sys, glob, json, re, hashlib
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data", "nanobench", "datasets", "dataset")
G = 9.81
SYNC_MIN_CC = 0.5
MASS_FLOWN = 0.04085          # kg, NanoBench's measured flying mass
SIM = dict(k_nominal=0.30, k_episode=[0.20, 0.45], k_low=[0.12, 0.18], k_high=[0.45, 0.60], sigma_nominal=0.5,
           sigma_swept=[0.3, 0.8], acc_bias0_per_axis=0.15, mass=0.032)
BLOCKS = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]          # s, batch-means block lengths
COLS = ["t", "px", "py", "pz", "qx", "qy", "qz", "qw", "vx", "vy", "vz", "imu_acc_x", "imu_acc_y", "imu_acc_z"]


def quat_R(qx, qy, qz, qw):
    """Scalar-last unit quaternion -> rotation matrices (n, 3, 3), body to world."""
    x, y, z, w = qx, qy, qz, qw
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], 1)


def bestlag(x, y, L=20):
    """Lag l (samples, parabolic refinement) at which x[i + l] best matches y[i]; peak and zero-lag correlation."""
    x = x - x.mean(0); y = y - y.mean(0)
    cc = []
    for l in range(-L, L + 1):
        a = x[max(0, l):len(x) + min(0, l)]; b = y[max(0, -l):len(y) - max(0, l)]
        cc.append(float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b))))
    cc = np.array(cc); i = int(np.argmax(cc))
    d = 0.5 * (cc[i - 1] - cc[i + 1]) / (cc[i - 1] - 2 * cc[i] + cc[i + 1]) if 0 < i < len(cc) - 1 else 0.0
    return float(i - L + d), float(cc[i]), float(cc[L])


PLANE_MIN_CC = 0.6           # body-plane accelerometer against motion capture, both axes, after 1 s smoothing
PLANE_MIN_SIGNAL = 0.15      # m/s^2: the check is applied only where the motion-capture body-plane force varies this much


def smooth(x, n):
    return np.apply_along_axis(lambda c: np.convolve(c, np.ones(n) / n, "same"), 0, x)


def plane_consistency(fb, R, a, air, dt):
    """Correlation, per body axis, of the accelerometer's body-plane specific force with the one implied by the
    motion-capture acceleration and attitude, R^T (a + g e3), both smoothed over 1 s; and the latter's spread. This checks
    the body-plane channels themselves: a world-frame correlation is dominated by tilt times gravity and can pass when
    the body-plane channels are broken."""
    n = max(int(round(1.0 / dt)), 1)
    fk = np.einsum("nji,nj->ni", R, a + np.array([0, 0, G]))[:, :2]
    fs, ks = smooth(fb, n)[air], smooth(fk, n)[air]
    return [float(np.corrcoef(fs[:, i], ks[:, i])[0, 1]) for i in range(2)], ks.std(0).tolist()


def erode(mask, n):
    """Shrink every run of True by n samples at both ends (drops take-off and landing transients)."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    out = np.zeros_like(mask)
    for s, e in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
        if e - s > 2 * n:
            out[s + n:e - n] = True
    return out


def segments(mask):
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def speed_class(name):
    for s in ("slow", "medium", "fast"):
        if f"_{s}" in name:
            return s
    return "other"


def load_all():
    files = sorted(glob.glob(os.path.join(DATA, "*.csv")))
    seen, dups, flights, excluded = {}, [], {}, {}
    for f in files:
        name = os.path.basename(f)[:-4]
        h = hashlib.md5(open(f, "rb").read()).hexdigest()
        if h in seen:
            dups.append([name, seen[h]]); continue
        seen[h] = name
        df = pd.read_csv(f)
        if df[COLS].isna().any().any():
            excluded[name] = "missing values"; continue
        t = df.t.values - df.t.values[0]
        dt = float(np.median(np.diff(t)))
        z = df.pz.values
        air = erode(z > np.percentile(z, 5) + 0.25, int(round(1.0 / dt)))
        if air.sum() * dt < 10:
            excluded[name] = "airborne for less than 10 s"; continue
        R = quat_R(df.qx.values, df.qy.values, df.qz.values, df.qw.values)
        p, v = df[["px", "py", "pz"]].values, df[["vx", "vy", "vz"]].values
        a = np.gradient(v, t, axis=0)
        f_raw = df[["imu_acc_x", "imu_acc_y", "imu_acc_z"]].values * G
        fw = np.einsum("nij,nj->ni", R, f_raw) - np.array([0, 0, G])
        lag, cc, cc0 = bestlag(fw[air], a[air])
        if cc < SYNC_MIN_CC or abs(lag) > 19:
            excluded[name] = f"IMU not synchronised with Vicon (peak correlation {cc:.2f})"; continue
        f_c = np.stack([np.interp(t + lag * dt, t, f_raw[:, j]) for j in range(3)], 1)
        pc, psig = plane_consistency(f_c[:, :2], R, a, air, dt)
        if min(psig) >= PLANE_MIN_SIGNAL and min(pc) < PLANE_MIN_CC:
            excluded[name] = f"body-plane accelerometer disagrees with motion capture (correlation {min(pc):.2f})"; continue
        txt =open(f[:-4] + "_metadata.yaml").read() if os.path.exists(f[:-4] + "_metadata.yaml") else ""
        rc = {k: int(v_) for k, v_ in re.findall(r"^  (\w+): (\d+)$", txt, re.M)}
        e1 = R[:, :, 0]
        psi = np.unwrap(np.arctan2(e1[:, 1], e1[:, 0]))
        flights[name] = dict(t=t, dt=dt, air=air, R=R, p=p, v=v, a=a, f=f_c, psi=psi, lag_ms=lag * dt * 1e3, cc=cc, plane_cc=pc, plane_signal=psig,
                             imu_frac=rc.get("imu", np.nan) / max(rc.get("vicon", 1), 1), speed=speed_class(name),
                             traj=name.split("_rep")[0])
    return flights, dups, excluded


def drag_fit(flights, names):
    """Within-flight least squares f_i = -k_i v_i + c_flight,i (body plane, per axis); full 2x2 matrix; quadratic check."""
    Fd, Vd, Q = [], [], []
    for n in names:
        d = flights[n]; m = d["air"]
        F, V = d["fb"][m], d["vb"][m]
        Fd.append(F - F.mean(0)); Vd.append(V - V.mean(0))
        q = V * np.abs(V); Q.append(q - q.mean(0))
    Fd, Vd, Q = np.concatenate(Fd), np.concatenate(Vd), np.concatenate(Q)
    k = np.array([-np.sum(Fd[:, i] * Vd[:, i]) / np.sum(Vd[:, i] ** 2) for i in range(2)])
    Kfull = -np.linalg.lstsq(Vd, Fd, rcond=None)[0].T
    res = Fd + k * Vd
    r2 = 1 - res.var(0) / Fd.var(0)
    quad = []
    for i in range(2):
        X = np.c_[-Vd[:, i], -Q[:, i]]
        co, *_ = np.linalg.lstsq(X, Fd[:, i], rcond=None)
        r2q = 1 - np.var(Fd[:, i] - X @ co) / Fd[:, i].var()
        quad.append(dict(k1=float(co[0]), k2=float(co[1]), R2_linear=float(r2[i]), R2_quadratic=float(r2q)))
    return k, Kfull, r2, quad


def block_var(series_list, groups, nb):
    """Within-flight variance of non-overlapping block means of nb samples, averaged over the two axes. Each flight's
    own mean was removed upstream (its intercept), so the block means are centred per flight and divided by N - G."""
    means, gid = [], []
    for s, g in zip(series_list, groups):
        for i0 in range(0, len(s) - nb + 1, nb):
            means.append(s[i0:i0 + nb].mean(0)); gid.append(g)
    means, gid = np.array(means), np.array(gid)
    for g in np.unique(gid):
        means[gid == g] -= means[gid == g].mean(0)
    return float(np.mean(np.sum(means ** 2, 0) / (len(means) - len(np.unique(gid))))), int(len(means))


def batch_sigma(series_list, groups, dt):
    """Equivalent white 100 Hz sigma from block means: sigma_eq(B)^2 = Var(block mean over B) * B / 0.01 s."""
    out = {}
    for B in BLOCKS:
        var, nblk = block_var(series_list, groups, max(int(round(B / dt)), 1))
        out[str(B)] = dict(sigma_eq=float(np.sqrt(var * B / 0.01)), blocks=nblk)
    return out


def euroc_sigma():
    """The same batch-means sigma on EuRoC's drag residuals (exp19 data), for a like-for-like comparison."""
    try:
        sys.path.insert(0, os.path.join(ROOT, "experiments"))
        import exp19_euroc as e19
    except Exception:
        return None
    seqs = sorted(s for s in glob.glob(os.path.join(e19.DATA, "*")) if os.path.isdir(s))
    series, loaded = [], []
    for s in seqs:
        d = e19.load(s)
        if d is None:
            continue
        f2, v2, psi, tS = e19.body_plane(d)
        m = e19.airborne(d)
        loaded.append((os.path.basename(s), f2[m], v2[m], d["t"][m]))
    if not loaded:
        return None
    Fd = np.concatenate([f - f.mean(0) for _, f, _, _ in loaded]); Vd = np.concatenate([v - v.mean(0) for _, _, v, _ in loaded])
    k = np.array([-np.sum(Fd[:, i] * Vd[:, i]) / np.sum(Vd[:, i] ** 2) for i in range(2)])
    for name, f, v, t in loaded:
        r = (f - f.mean(0)) + k * (v - v.mean(0))
        series.append(r)
    dt = float(np.median(np.diff(loaded[0][3])))
    return dict(k=k.tolist(), sigma_per_sample=float(np.sqrt(np.mean(np.concatenate(series).var(0)))), dt=dt,
                batch=batch_sigma(series, list(range(len(series))), dt), sequences=[l[0] for l in loaded])


if __name__ == "__main__":
    if not os.path.isdir(DATA):
        raise SystemExit(f"NanoBench not found under {DATA}: git clone https://github.com/syediu/nanobench data/nanobench")
    flights, dups, excluded = load_all()
    names = sorted(flights)
    print(f"flights: {len(names)} usable, {len(dups)} duplicates dropped, {len(excluded)} excluded: {excluded}")
    out = dict(source=dict(dataset="NanoBench", arxiv="2603.09908", repo="https://github.com/syediu/nanobench", commit="934a1ab",
                           mass_flown=MASS_FLOWN, files_total=len(dups) + len(names) + len(excluded)),
               simulator=SIM, duplicates=dups, excluded=excluded)

    for n in names:
        d = flights[n]
        d["fb"] = d["f"][:, :2]                                              # body-plane specific force (IMU axes)
        d["vb"] = np.einsum("nji,nj->ni", d["R"], d["v"])[:, :2]             # body-plane velocity, R^T v
        d["fk"] = d["f"] - np.einsum("nji,nj->ni", d["R"], d["a"] + np.array([0, 0, G]))   # kinematic error, body frame
    air_s = {n: float(flights[n]["air"].sum() * flights[n]["dt"]) for n in names}
    hd = {n: float(np.degrees(np.ptp(flights[n]["psi"][flights[n]["air"]]))) for n in names}
    out["flights"] = {n: dict(airborne_s=air_s[n], heading_span_deg=hd[n], lag_ms=flights[n]["lag_ms"], sync_cc=flights[n]["cc"],
                              imu_raw_fraction=flights[n]["imu_frac"], speed=flights[n]["speed"], trajectory=flights[n]["traj"])
                      for n in names}
    out["summary"] = dict(usable=len(names), airborne_min=sum(air_s.values()) / 60, heading_span_deg_median=float(np.median(list(hd.values()))),
                          heading_span_deg_range=[float(min(hd.values())), float(max(hd.values()))],
                          lag_ms_median_abs=float(np.median([abs(flights[n]["lag_ms"]) for n in names])))

    # ---------------- (A) drag model and noise
    k, Kfull, r2, quad = drag_fit(flights, names)
    print("k (x, y):", k, "R2 within:", r2, "full K:", Kfull.tolist())
    res_series, res_groups, per_flight = [], [], {}
    Fb_all, Vb_all = [], []
    for n in names:
        d = flights[n]; m = d["air"]
        F, V = d["fb"][m], d["vb"][m]
        c = F.mean(0) + k * V.mean(0)                                        # this flight's intercept
        d["c"] = c
        for s, e in segments(m):
            res_series.append(d["fb"][s:e] - (-k * d["vb"][s:e] + c)); res_groups.append(n)
        Fb_all.append(F - c); Vb_all.append(V)
        pf = dict(intercept=c.tolist(), beta_int=float(np.linalg.norm(c)),
                  beta_kin=float(np.linalg.norm(d["fk"][m][:, :2].mean(0))), beta_kin_vec=d["fk"][m][:, :2].mean(0).tolist(),
                  v_rms=float(np.sqrt(np.mean(np.sum(V ** 2, 1)))))
        kk = []
        for i in range(2):
            vi = V[:, i] - V[:, i].mean()
            kk.append(float(-np.sum((F[:, i] - F[:, i].mean()) * vi) / np.sum(vi ** 2)) if np.sqrt(np.mean(vi ** 2)) > 0.3 else float("nan"))
        pf["k"] = kk
        per_flight[n] = pf
    Fb_all, Vb_all = np.concatenate(Fb_all), np.concatenate(Vb_all)
    bins = {}
    for i, ax in enumerate("xy"):
        qb = np.quantile(Vb_all[:, i], np.linspace(0.02, 0.98, 14))
        bx, by = [], []
        for a_, b_ in zip(qb[:-1], qb[1:]):
            sel = (Vb_all[:, i] >= a_) & (Vb_all[:, i] < b_)
            bx.append(float(Vb_all[sel, i].mean())); by.append(float(Fb_all[sel, i].mean()))
        bx_, by_ = np.array(bx), np.array(by)
        bins[ax] = dict(v=bx, f=by, R2_binned=float(1 - np.sum((by_ + k[i] * bx_) ** 2) / np.sum((by_ - by_.mean()) ** 2)))
    res_all = np.concatenate(res_series)
    by_speed = {}
    for s in ("slow", "medium", "fast", "other"):
        sub = [n for n in names if flights[n]["speed"] == s]
        if len(sub) >= 3:
            ks, _, r2s, _ = drag_fit(flights, sub)
            by_speed[s] = dict(flights=len(sub), k=ks.tolist(), R2=r2s.tolist())
    strict = [n for n in names if flights[n]["cc"] >= 0.8 and flights[n]["imu_frac"] >= 0.85]
    ks_strict, _, r2_strict, _ = drag_fit(flights, strict)
    kpf = np.array([per_flight[n]["k"] for n in names])
    out["drag"] = dict(k=k.tolist(), R2_within=r2.tolist(), K_full=Kfull.tolist(), bins=bins, quadratic=quad, by_speed=by_speed,
                       strict_gate=dict(flights=len(strict), k=ks_strict.tolist(), R2=r2_strict.tolist()),
                       per_flight_k=dict(x=dict(n=int(np.isfinite(kpf[:, 0]).sum()), median=float(np.nanmedian(kpf[:, 0])),
                                                q25=float(np.nanquantile(kpf[:, 0], .25)), q75=float(np.nanquantile(kpf[:, 0], .75)),
                                                min=float(np.nanmin(kpf[:, 0])), max=float(np.nanmax(kpf[:, 0]))),
                                         y=dict(n=int(np.isfinite(kpf[:, 1]).sum()), median=float(np.nanmedian(kpf[:, 1])),
                                                q25=float(np.nanquantile(kpf[:, 1], .25)), q75=float(np.nanquantile(kpf[:, 1], .75)),
                                                min=float(np.nanmin(kpf[:, 1])), max=float(np.nanmax(kpf[:, 1])))),
                       k_at_sim_mass_if_rotor_drag=float(np.mean(k) * np.sqrt(MASS_FLOWN / SIM["mass"])))
    out["noise"] = dict(sigma_per_sample=float(np.sqrt(np.mean(res_all.var(0)))), batch=batch_sigma(res_series, res_groups, flights[names[0]]["dt"]))
    eu = euroc_sigma()
    if eu is not None:
        out["noise"]["euroc_same_method"] = eu
    print("drag bins R2:", {a: bins[a]["R2_binned"] for a in bins}, "by speed:", by_speed, "strict:", ks_strict)
    print("noise:", out["noise"]["sigma_per_sample"], {b: round(v["sigma_eq"], 3) for b, v in out["noise"]["batch"].items()})
    if eu is not None:
        print("EuRoC same method:", eu["sigma_per_sample"], {b: round(v["sigma_eq"], 3) for b, v in eu["batch"].items()})

    # ---------------- (B) body-fixed error
    # (i) the drag-fit intercept: the IMU's body-plane specific force at zero airspeed, i.e. the body-fixed error b that
    #     the flight model a = F_T t_z + B(b - k v) carries (accelerometer offset plus the IMU's tilt to the thrust axis);
    # (ii) the kinematic mean f - R^T (a + g e3): the same plus the tilt of the motion-capture body frame to the IMU.
    def stats(x):
        return dict(median=float(np.median(x)), q25=float(np.quantile(x, .25)), q75=float(np.quantile(x, .75)),
                    min=float(x.min()), max=float(x.max()), rms=float(np.sqrt(np.mean(x ** 2))))
    ivec = np.array([per_flight[n]["intercept"] for n in names]); bvec = np.array([per_flight[n]["beta_kin_vec"] for n in names])
    tilt = (bvec - ivec) / G
    out["bias"] = dict(offset_zero_airspeed=dict(**stats(np.linalg.norm(ivec, axis=1)), vector_mean=ivec.mean(0).tolist(),
                                                 vector_std_across_flights=ivec.std(0).tolist()),
                       vs_mocap_frame=dict(**stats(np.linalg.norm(bvec, axis=1)), vector_mean=bvec.mean(0).tolist(),
                                           vector_std_across_flights=bvec.std(0).tolist()),
                       mocap_frame_tilt_deg=dict(mean=np.degrees(tilt.mean(0)).tolist(), std=np.degrees(tilt.std(0)).tolist()),
                       sim_rms=float(SIM["acc_bias0_per_axis"] * np.sqrt(2)))
    out["per_flight"] = per_flight
    print("bias:", out["bias"])

    # ---------------- (C) recovery at a held course
    # accelerometer error in the world frame (horizontal), per flight with its own mean removed, for the white-noise floor
    ew, ew_groups = [], []
    for n in names:
        d = flights[n]; m = d["air"]
        e = np.einsum("nij,nj->ni", d["R"], d["f"])[:, :2] - d["a"][:, :2]
        e_m = e[m].mean(0)
        for s, e_ in segments(m):
            ew.append(e[s:e_] - e_m); ew_groups.append(n)
    dt0 = flights[names[0]]["dt"]
    q_of = {}
    out["recovery"] = {}
    for variant in ("raw", "calibrated"):
        rec = {}
        for T in (1.0, 2.0, 4.0, 6.0, 8.0):
            rows = []
            for n in names:
                d = flights[n]; t, R, v, p, m, dt = d["t"], d["R"], d["v"], d["p"], d["air"], d["dt"]
                i_air = np.where(m)[0]
                b0 = np.zeros(3) if variant == "raw" else d["fk"][i_air[0]: i_air[0] + int(round(5 / dt))].mean(0)
                aw = np.einsum("nij,nj->ni", R, d["f"] - b0) - np.array([0, 0, G])
                nT = int(round(T / dt))
                for i0 in range(i_air[0], len(t) - nT, int(round(max(T / 4, 0.25) / dt))):
                    sl = slice(i0, i0 + nT + 1)
                    if not m[sl].all():
                        continue
                    acc = aw[sl, :2]
                    vv = v[i0, :2] + np.concatenate([np.zeros((1, 2)), np.cumsum((acc[1:] + acc[:-1]) / 2 * dt, 0)])
                    pp = p[i0, :2] + np.concatenate([np.zeros((1, 2)), np.cumsum((vv[1:] + vv[:-1]) / 2 * dt, 0)])
                    dp = pp[-1] - p[i0 + nT, :2]; dv = vv[-1] - v[i0 + nT, :2]
                    tt = t[sl] - t[i0]; u = np.exp(1j * d["psi"][sl])
                    m1 = np.trapezoid(u, tt); m2 = np.trapezoid((T - tt) * u, tt); mu = m2 - T / 2 * m1
                    corr = dp - T / 2 * dv
                    rows.append(dict(seq=n, dp2=float(dp @ dp), corr2=float(corr @ corr), dv2=float(dv @ dv),
                                     mu_n=float(abs(mu) / (T * T / 4)), rho_d=float(abs(m2) / (T * T / 2))))
            dp2 = np.array([r["dp2"] for r in rows]); c2 = np.array([r["corr2"] for r in rows])
            mun = np.array([r["mu_n"] for r in rows]); rd = np.array([r["rho_d"] for r in rows])
            # bootstrap over flights for the share removed
            seqs = np.array([r["seq"] for r in rows]); us = np.unique(seqs)
            idx = {s_: np.where(seqs == s_)[0] for s_ in us}
            rng = np.random.default_rng(20)
            boots = []
            for _ in range(2000):
                pick = np.concatenate([idx[s_] for s_ in rng.choice(us, len(us))])
                boots.append(1 - c2[pick].mean() / dp2[pick].mean())
            q = block_var(ew, ew_groups, max(int(round(T / dt0)), 1))[0] * T     # m^2/s^3 per axis, at the time scale T
            q_of[str(T)] = q
            rec[str(T)] = dict(n=len(rows), flights=int(len(us)), dp2=float(dp2.mean()), corr2=float(c2.mean()),
                               removed=float(1 - c2.mean() / dp2.mean()), removed_ci=[float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
                               mu_n_median=float(np.median(mun)), mu_n_p90=float(np.quantile(mun, .9)), rho_d_min=float(rd.min()),
                               q=q, floor_pred=float(2 * q * T ** 3 / 12), corr2_over_floor=float(c2.mean() / (2 * q * T ** 3 / 12)),
                               windows=[dict(seq=r["seq"], dp2=r["dp2"], corr2=r["corr2"], mu_n=r["mu_n"]) for r in rows])
            print(f"{variant} T={T}: n={len(rows)} E|dp|^2={dp2.mean():.4f} E|corr|^2={c2.mean():.5f} removed {rec[str(T)]['removed']:.4f} "
                  f"CI {rec[str(T)]['removed_ci']} |m|/(T^2/4) med {np.median(mun):.3f}; floor pred {2 * q * T ** 3 / 12:.5f} ratio {rec[str(T)]['corr2_over_floor']:.2f}")
        Ts = np.array([1.0, 2.0, 4.0, 6.0, 8.0])
        rec["slope_dp2"] = float(np.polyfit(np.log(Ts), np.log([rec[str(T)]["dp2"] for T in Ts]), 1)[0])
        rec["slope_corr2"] = float(np.polyfit(np.log(Ts), np.log([rec[str(T)]["corr2"] for T in Ts]), 1)[0])
        print(f"{variant}: log-log slope E|dp|^2 {rec['slope_dp2']:.2f}, E|corr|^2 {rec['slope_corr2']:.2f}")
        out["recovery"][variant] = rec

    # ---------------- (D) information law, near-singular regime (record only)
    kk = k
    Tw = 4.0
    rows = []
    for n in names:
        d = flights[n]; t, m, dt = d["t"], d["air"], d["dt"]
        y = d["fb"] + kk * d["vb"]
        nW = int(round(Tw / dt))
        for i0 in range(0, len(t) - nW, int(round(1.0 / dt))):
            sl = slice(i0, i0 + nW)
            if not m[sl].all():
                continue
            ps = d["psi"][sl]; c, s = np.cos(ps), np.sin(ps)
            H = np.zeros((2 * nW, 4))
            H[0::2, 0], H[0::2, 1] = kk[0] * c, kk[0] * s
            H[1::2, 0], H[1::2, 1] = -kk[1] * s, kk[1] * c
            H[0::2, 2] = 1; H[1::2, 3] = 1
            th, *_ = np.linalg.lstsq(H, y[sl].reshape(-1), rcond=None)
            rows.append(dict(x=float(1 / (1 - abs(np.mean(np.exp(1j * ps))) ** 2)), w2=float(np.sum(th[:2] ** 2) / 2)))
    x = np.array([r["x"] for r in rows]); w2 = np.array([r["w2"] for r in rows])
    qb = np.quantile(x, np.linspace(0, 1, 7)); bx, byy = [], []
    for a_, b_ in zip(qb[:-1], qb[1:]):
        sel = (x >= a_) & (x <= b_)
        bx.append(float(x[sel].mean())); byy.append(float(w2[sel].mean()))
    out["information"] = dict(windows=len(rows), x_min=float(x.min()), x_median=float(np.median(x)), x_p05=float(np.quantile(x, .05)),
                              bins=dict(x=bx, w2=byy), loglog_slope=float(np.polyfit(np.log(bx), np.log(byy), 1)[0]),
                              wind_rms_median=float(np.sqrt(np.median(w2))))
    print("information (record only):", {k_: v for k_, v in out["information"].items() if k_ != "bins"})

    json.dump(out, open(os.path.join(ROOT, "results", "exp20_nanobench.json"), "w"), indent=1)
    print("wrote results/exp20_nanobench.json")
