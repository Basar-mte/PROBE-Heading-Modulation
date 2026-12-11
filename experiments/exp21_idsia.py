"""A second real nano-quadrotor: the IDSIA nano-drone system-identification benchmark (Busetto, Cereda, Forgione, Maroni,
Piga & Palossi, Control Engineering Practice 172:106871, 2026; github.com/idsia-robotics/nanodrone-sysid-benchmark).
A Crazyflie 2.1 Brushless (45 g, the mass in the benchmark's processing code) flown indoors (still air) in a
motion-capture arena: 15 flights of about 60 s (square, random, chirp, melon), 100 Hz.

Released data (main branch, data/{train,test}): the onboard state estimate (position, velocity, attitude, body rates),
motor speeds, and the onboard accelerometer's specific force rotated into body axes (ax/ay/az_body), zero-phase low-pass
filtered at 25 Hz by the authors. The unprocessed CSVs (dev branch, data/real/raw/csv) add the motion-capture POSITION
(no motion-capture attitude) and the specific force in the world frame, resampled by nearest neighbour over Wi-Fi gaps.

What the data can do (the same definitions as exp20, so the two airframes compare directly):
  (A) the drag-to-mass coefficient k (within-flight least squares of body-plane specific force on body-plane velocity),
      with a velocity-source check on the unprocessed files: onboard-estimated velocity against velocity differentiated
      from the motion-capture position;
  (B) the body-fixed error at zero airspeed (the drag-fit intercept), per flight;
  (C) the in-band accelerometer noise as an equivalent white 100 Hz sigma from batch means.
What it cannot do: the recovery test needs ground-truth attitude and velocity independent of the IMU, and the released
velocity and attitude are the onboard (IMU-driven) estimate; the heading laws need heading changes, and the heading
wanders only 29-40 deg per flight.
Reads data/idsia/{processed,raw}/*.csv. Download (commits in data/idsia/COMMITS.txt):
  processed: https://media.githubusercontent.com/media/idsia-robotics/nanodrone-sysid-benchmark/<main>/data/{train,test}/<f>.csv
  raw:       https://media.githubusercontent.com/media/idsia-robotics/nanodrone-sysid-benchmark/<dev>/data/real/raw/csv/<f>.csv
Writes results/exp21_idsia.json."""
import os, sys, glob, json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from exp20_nanobench import (quat_R, erode, segments, drag_fit, batch_sigma, block_var, plane_consistency, smooth, BLOCKS, SIM, G,
                             PLANE_MIN_CC, PLANE_MIN_SIGNAL)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data", "idsia")
MASS = 0.045


def heading(R):
    return np.unwrap(np.arctan2(R[:, 1, 0], R[:, 0, 0]))


def load_processed():
    flights = {}
    for f in sorted(glob.glob(os.path.join(DATA, "processed", "*.csv"))):
        name = os.path.basename(f)[:-4]
        d = pd.read_csv(f)
        t = d.t.values; dt = float(np.median(np.diff(t)))
        R = quat_R(d.qx.values, d.qy.values, d.qz.values, d.qw.values)
        v = d[["vx", "vy", "vz"]].values
        air = erode(d.z.values > 0.25, int(round(1.0 / dt)))
        flights[name] = dict(t=t, dt=dt, air=air, R=R, fb=d[["ax_body", "ay_body"]].values,
                             vb=np.einsum("nji,nj->ni", R, v)[:, :2], psi=heading(R), traj=name.split("_")[0])
    return flights


def load_raw(names):
    """Unprocessed files: world-frame specific force rotated into body axes with the onboard attitude; body-plane velocity
    from the onboard estimate and from the motion-capture position (central difference over +-0.1 s)."""
    flights = {}
    for name in names:
        f = os.path.join(DATA, "raw", name + ".csv")
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f)
        t = d.t.values; dt = float(np.median(np.diff(t)))
        q = d[["qx", "qy", "qz", "qw"]].values
        q = q / np.linalg.norm(q, axis=1, keepdims=True)
        R = quat_R(*q.T)
        fb = np.einsum("nji,nj->ni", R, d[["ax", "ay", "az"]].values)[:, :2]
        pm = d[["x_poses", "y_poses", "z_poses"]].interpolate(limit_direction="both").values
        h = int(round(0.1 / dt))
        vm = np.full_like(pm, np.nan)
        vm[h:-h] = (pm[2 * h:] - pm[:-2 * h]) / (2 * h * dt)
        vm = pd.DataFrame(vm).bfill().ffill().values
        flying = d.is_flying.astype(bool).values if "is_flying" in d else np.ones(len(d), bool)
        air = erode(flying & (pm[:, 2] > 0.25), int(round(1.0 / dt)))
        gapfill = float(np.mean(np.diff(d.ros_timestamp_image_accel.values) == 0)) if "ros_timestamp_image_accel" in d else float("nan")
        # motion-capture acceleration; the position was resampled onto 100 Hz by nearest neighbour (steps), so it is
        # smoothed over 0.25 s before the double difference
        am = np.gradient(np.gradient(smooth(pm, int(round(0.25 / dt))), t, axis=0), t, axis=0)
        pc, psig = plane_consistency(fb, R, am, air, dt)
        flights[name] = dict(dt=dt, air=air, fb=fb, plane_cc=pc, plane_signal=psig, vb_onboard=np.einsum("nji,nj->ni", R, d[["vx", "vy", "vz"]].values)[:, :2],
                             vb_mocap=np.einsum("nji,nj->ni", R, vm)[:, :2], gapfill=gapfill,
                             v_diff_rms=float(np.sqrt(np.mean(np.sum((d[["vx", "vy"]].values - vm[:, :2])[air] ** 2, 1)))))
    return flights


if __name__ == "__main__":
    P = load_processed()
    all_names = sorted(P)
    if not all_names:
        raise SystemExit(f"no IDSIA files under {DATA}/processed (see the docstring for the download commands)")
    Rw = load_raw(all_names)
    excluded = {}
    for n in all_names:
        if n not in Rw:
            excluded[n] = "no unprocessed file for the body-plane check"; continue
        pc, psig = Rw[n]["plane_cc"], Rw[n]["plane_signal"]
        if min(psig) >= PLANE_MIN_SIGNAL and min(pc) < PLANE_MIN_CC:
            excluded[n] = f"body-plane accelerometer disagrees with motion capture (correlation x {pc[0]:.2f}, y {pc[1]:.2f})"
    names = [n for n in all_names if n not in excluded]
    print(f"body-plane gate: {len(names)} of {len(all_names)} flights kept; excluded: {excluded}")
    out = dict(source=dict(dataset="IDSIA nano-drone sysid benchmark", journal="Control Eng. Pract. 172:106871 (2026)",
                           repo="https://github.com/idsia-robotics/nanodrone-sysid-benchmark",
                           commits=open(os.path.join(DATA, "COMMITS.txt")).read().split(), mass=MASS,
                           vehicle="Crazyflie 2.1 Brushless"), simulator=SIM, excluded=excluded,
               plane_check={n: dict(cc=Rw[n]["plane_cc"], signal=Rw[n]["plane_signal"]) for n in all_names if n in Rw})
    hd = {n: float(np.degrees(np.ptp(P[n]["psi"][P[n]["air"]]))) for n in names}
    win = []
    for n in names:
        ps = P[n]["psi"]; m = P[n]["air"]; nW = int(round(4.0 / P[n]["dt"]))
        for i0 in range(0, len(ps) - nW, int(round(1.0 / P[n]["dt"]))):
            if m[i0:i0 + nW].all():
                r = abs(np.mean(np.exp(1j * ps[i0:i0 + nW]))); win.append(1 / (1 - r * r))
    out["summary"] = dict(flights=len(names), airborne_min=float(sum(P[n]["air"].sum() * P[n]["dt"] for n in names) / 60),
                          heading_span_deg=dict(median=float(np.median(list(hd.values()))), min=float(min(hd.values())), max=float(max(hd.values()))),
                          window4s_inv_one_minus_rho2=dict(min=float(np.min(win)), median=float(np.median(win))))
    print("summary:", out["summary"])

    # ---------------- (A) drag, (B) offset, (C) noise on the released data
    k, Kfull, r2, quad = drag_fit(P, names)
    res_series, res_groups, per_flight, Fb_all, Vb_all = [], [], {}, [], []
    for n in names:
        d = P[n]; m = d["air"]
        F, V = d["fb"][m], d["vb"][m]
        c = F.mean(0) + k * V.mean(0)
        for s, e in segments(m):
            res_series.append(d["fb"][s:e] - (-k * d["vb"][s:e] + c)); res_groups.append(n)
        Fb_all.append(F - c); Vb_all.append(V)
        kk = []
        for i in range(2):
            vi = V[:, i] - V[:, i].mean()
            kk.append(float(-np.sum((F[:, i] - F[:, i].mean()) * vi) / np.sum(vi ** 2)))
        per_flight[n] = dict(k=kk, intercept=c.tolist(), offset=float(np.linalg.norm(c)), heading_span_deg=hd[n], trajectory=d["traj"])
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
    by_traj = {}
    for tr in sorted(set(P[n]["traj"] for n in names)):
        sub = [n for n in names if P[n]["traj"] == tr]
        kt, _, r2t, _ = drag_fit(P, sub)
        by_traj[tr] = dict(flights=len(sub), k=kt.tolist(), R2=r2t.tolist())
    kpf = np.array([per_flight[n]["k"] for n in names])
    out["drag"] = dict(k=k.tolist(), R2_within=r2.tolist(), K_full=Kfull.tolist(), bins=bins, quadratic=quad, by_trajectory=by_traj,
                       per_flight_k={ax: dict(median=float(np.median(kpf[:, i])), q25=float(np.quantile(kpf[:, i], .25)),
                                              q75=float(np.quantile(kpf[:, i], .75)), min=float(kpf[:, i].min()), max=float(kpf[:, i].max()))
                                     for i, ax in enumerate("xy")})
    print("k:", k, "R2:", r2, "binned:", {a: bins[a]["R2_binned"] for a in bins}, "by trajectory:", by_traj)
    iv = np.array([per_flight[n]["intercept"] for n in names]); io = np.linalg.norm(iv, axis=1)
    out["bias"] = dict(offset_zero_airspeed=dict(median=float(np.median(io)), q25=float(np.quantile(io, .25)), q75=float(np.quantile(io, .75)),
                                                 min=float(io.min()), max=float(io.max()), rms=float(np.sqrt(np.mean(io ** 2))),
                                                 vector_mean=iv.mean(0).tolist(), vector_std_across_flights=iv.std(0).tolist()),
                       sim_rms=float(SIM["acc_bias0_per_axis"] * np.sqrt(2)))
    res_all = np.concatenate(res_series)
    out["noise"] = dict(sigma_per_sample=float(np.sqrt(np.mean(res_all.var(0)))), batch=batch_sigma(res_series, res_groups, P[names[0]]["dt"]))
    print("offset:", out["bias"]["offset_zero_airspeed"])
    print("noise:", {b: round(v["sigma_eq"], 3) for b, v in out["noise"]["batch"].items()})
    out["per_flight"] = per_flight

    # ---------------- sensitivity: every released flight, without the body-plane gate
    ka, _, r2a, _ = drag_fit(P, all_names)
    sa_ser, sa_grp, sa_off = [], [], []
    for n in all_names:
        d = P[n]; m = d["air"]; c = d["fb"][m].mean(0) + ka * d["vb"][m].mean(0); sa_off.append(np.linalg.norm(c))
        for s_, e_ in segments(m):
            sa_ser.append(d["fb"][s_:e_] - (-ka * d["vb"][s_:e_] + c)); sa_grp.append(n)
    out["all_flights"] = dict(flights=len(all_names), k=ka.tolist(), R2_within=r2a.tolist(),
                              offset=dict(median=float(np.median(sa_off)), rms=float(np.sqrt(np.mean(np.square(sa_off)))),
                                          min=float(np.min(sa_off)), max=float(np.max(sa_off))),
                              sigma_eq={str(B): batch_sigma(sa_ser, sa_grp, P[all_names[0]]["dt"])[str(B)]["sigma_eq"] for B in (1.0, 2.0, 4.0)},
                              per_flight={n: dict(k=[float(x) for x in (
                                  [-np.sum((P[n]["fb"][P[n]["air"]][:, i] - P[n]["fb"][P[n]["air"]][:, i].mean()) * (P[n]["vb"][P[n]["air"]][:, i] - P[n]["vb"][P[n]["air"]][:, i].mean()))
                                   / np.sum((P[n]["vb"][P[n]["air"]][:, i] - P[n]["vb"][P[n]["air"]][:, i].mean()) ** 2) for i in range(2)])],
                                  offset=float(o)) for n, o in zip(all_names, sa_off)})
    print("all flights (no gate):", {k_: v for k_, v in out["all_flights"].items() if k_ != "per_flight"})

    # ---------------- cross-checks on the unprocessed files: velocity source, offsets and noise before filtering
    Rw = {n: Rw[n] for n in names if n in Rw}
    rn = sorted(Rw)
    if rn:
        chk = {}
        for src in ("vb_onboard", "vb_mocap"):
            fl = {n: dict(air=Rw[n]["air"], fb=Rw[n]["fb"], vb=Rw[n][src]) for n in rn}
            ks, _, r2s, _ = drag_fit(fl, rn)
            ser, grp, offs = [], [], []
            for n in rn:
                m = fl[n]["air"]; c = fl[n]["fb"][m].mean(0) + ks * fl[n]["vb"][m].mean(0); offs.append(c)
                for s, e in segments(m):
                    ser.append(fl[n]["fb"][s:e] - (-ks * fl[n]["vb"][s:e] + c)); grp.append(n)
            offs = np.array(offs)
            chk[src] = dict(k=ks.tolist(), R2_within=r2s.tolist(), offset_median=float(np.median(np.linalg.norm(offs, axis=1))),
                            offset_vector_mean=offs.mean(0).tolist(),
                            sigma_eq={str(B): batch_sigma(ser, grp, Rw[rn[0]]["dt"])[str(B)]["sigma_eq"] for B in (1.0, 2.0, 4.0)})
        out["raw_check"] = dict(flights=len(rn), velocity_sources=chk,
                                gapfill_share=dict(median=float(np.median([Rw[n]["gapfill"] for n in rn])),
                                                   max=float(np.max([Rw[n]["gapfill"] for n in rn]))),
                                onboard_minus_mocap_velocity_rms=float(np.median([Rw[n]["v_diff_rms"] for n in rn])))
        print("raw check:", json.dumps(out["raw_check"], indent=1))

    json.dump(out, open(os.path.join(ROOT, "results", "exp21_idsia.json"), "w"), indent=1)
    print("wrote results/exp21_idsia.json")
