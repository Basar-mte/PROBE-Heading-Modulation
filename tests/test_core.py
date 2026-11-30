"""WP1 acceptance tests for the simulator core (run: python tests/test_core.py)."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from probe.params import VehicleParams, SensorParams, ControlParams, SimParams
from probe.dynamics import RigidBody
from probe.wind import Wind
from probe.sensors import Sensors, FloorMap
from probe.reference import PathReference, random_waypoints
from probe.controller import Controller, ProbeSignal
from probe.mathutil import quat_to_rot, rot_to_euler, mTv, wrap_angle


def fly(N=8, T_end=20.0, A=0.0, omega=2 * np.pi * 0.5, dv=0.0, wind_speed=1.5, sigma_g=0.3,
        seed=0, noise=False, integrator="rk4", verbose=True):
    rng = np.random.default_rng(seed)
    vp, sp, cp, sm = VehicleParams(), SensorParams(), ControlParams(), SimParams()
    dt = 1.0 / sp.rate
    body = RigidBody(N, vp)
    wps = random_waypoints(N, 6, rng)
    yaw0 = np.arctan2(wps[:, 1, 1] - wps[:, 0, 1], wps[:, 1, 0] - wps[:, 0, 0])
    p0 = np.concatenate([wps[:, 0], np.full((N, 1), sm.height)], axis=1)
    body.reset(p0, yaw0)
    wind = Wind(N, rng, mean_speed=wind_speed, mean_dir=rng.uniform(-np.pi, np.pi, N), sigma_g=sigma_g, tau_w=4.0)
    floor = FloorMap(N, rng)
    sens = Sensors(N, sp, rng, dt, yaw0=yaw0)
    ref = PathReference(wps, cp.speed, cp.ref_tau, sm.height)
    ctl = Controller(N, vp, cp)
    probe = ProbeSignal(N, dt)
    probe.command(A=np.full(N, A), omega=np.full(N, omega), dv=np.full(N, dv))
    steps = int(T_end / dt)
    log = dict(t=[], e_pos=[], e_yaw=[], acc_check=[], psi_rate=[], tilt=[], e_z=[])
    t0 = time.time()
    for n in range(steps):
        t = n * dt
        w = wind.value()
        for _ in range(sm.n_sub):
            body.step(sm.dt_phys, w, integrator=integrator)
            wind.step(sm.dt_phys)
        meas = sens.measure(body, floor, noise=noise)
        p_ref, v_ref, a_ref, course, course_rate = ref.step(dt)
        n_hat = np.stack([-np.sin(course), np.cos(course), np.zeros(N)], axis=1)
        psi_ref, psi_rate_ref, d, dd, ddd = probe.step(course, course_rate, n_hat)
        # perfect state feedback (true state), true wind and k for the feed-forward
        R = quat_to_rot(body.q)
        T, tau = ctl.compute(body.p, body.v, R, body.om, p_ref + d, v_ref + dd, a_ref + ddd,
                             psi_ref, psi_rate_ref, k_hat=body.k[:, :2], w_hat=w[:, :2])
        body.set_command(T, tau)
        # checks
        roll, pitch, yaw = rot_to_euler(R)
        v_air_b = mTv(R, body.v - w)
        acc_pred = -body.k[:, :2] * v_air_b[:, :2] + sens.b_acc
        log["t"].append(t)
        log["e_pos"].append(np.linalg.norm((body.p - p_ref - d)[:, :2], axis=1))
        log["e_z"].append(body.p[:, 2] - p_ref[:, 2])
        log["e_yaw"].append(wrap_angle(yaw - psi_ref))
        log["acc_check"].append(np.abs(meas["acc"][:, :2] - acc_pred).max())
        log["psi_rate"].append(body.om[:, 2])
        log["tilt"].append(np.hypot(roll, pitch))
    el = time.time() - t0
    for k_ in log:
        log[k_] = np.asarray(log[k_])
    if verbose:
        sl = slice(int(3 / dt), None)
        print(f"N={N} T={T_end}s A={np.degrees(A):.0f}deg dv={dv} wind={wind_speed} noise={noise} int={integrator}")
        print(f"  wall {el:.2f}s  ({el / steps / N * 1e6:.1f} us per env-tick incl. {sm.n_sub} phys steps)")
        print(f"  pos err RMS after 3s: {np.sqrt(np.mean(log['e_pos'][sl] ** 2)):.4f} m   max {log['e_pos'][sl].max():.3f} m")
        print(f"  z err RMS: {np.sqrt(np.mean(log['e_z'][sl] ** 2)):.4f} m")
        print(f"  yaw err RMS after 3s: {np.degrees(np.sqrt(np.mean(log['e_yaw'][sl] ** 2))):.2f} deg  max {np.degrees(np.abs(log['e_yaw'][sl]).max()):.2f}")
        print(f"  achieved yaw-rate RMS: {np.sqrt(np.mean(log['psi_rate'][sl] ** 2)):.2f} rad/s  (ref RMS {A * omega / np.sqrt(2):.2f})")
        print(f"  tilt RMS: {np.degrees(np.sqrt(np.mean(log['tilt'][sl] ** 2))):.2f} deg")
        print(f"  max |acc_meas - (-k v_air + b)| (noise-free identity): {log['acc_check'].max():.2e} m/s^2")
    return log


if __name__ == "__main__":
    # 1) hover trim and path tracking in still air, no dither
    fly(N=8, A=0.0, wind_speed=0.0, sigma_g=0.0)
    # 2) wind + gusts, no dither
    fly(N=8, A=0.0)
    # 3) dither 30 deg at 0.5 Hz in wind
    fly(N=8, A=np.radians(30), omega=2 * np.pi * 0.5)
    # 4) dither 60 deg at 1 Hz in wind (demanding)
    fly(N=8, A=np.radians(60), omega=2 * np.pi * 1.0)
    # 5) lateral excursion 0.3 m/s
    fly(N=8, A=0.0, dv=0.3)
    # 6) integrator check: heun vs rk4 on the same seed
    l1 = fly(N=4, A=np.radians(30), T_end=10, integrator="rk4", verbose=False)
    l2 = fly(N=4, A=np.radians(30), T_end=10, integrator="heun", verbose=False)
    print("heun vs rk4 pos-error difference (max):", np.abs(l1["e_pos"] - l2["e_pos"]).max())
    # 7) timing at N=128
    fly(N=128, A=np.radians(30), T_end=5.0, noise=True)
