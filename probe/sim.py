"""Closed-loop simulation: vehicle + wind + sensors + estimator + reference + controller.

The controller flies on the ESTIMATED state (odometry position integrated
from the estimated velocity), so estimation error during optic-flow dropouts
becomes real path error. The reference path lives in the odometry frame,
which coincides with the world frame at t = 0.
"""
import numpy as np
from .params import VehicleParams, SensorParams, ControlParams, SimParams
from .dynamics import RigidBody
from .wind import Wind
from .sensors import Sensors, FloorMap
from .reference import PathReference, random_waypoints
from .controller import Controller, ProbeSignal
from .estimator import WindUKF, PosWindUKF, InertialKF
from .mathutil import quat_to_rot, rot_to_euler, wrap_angle, mTv


class Simulation:
    SETTLE = 1.0   # s after reacquisition at which the settled drift is read

    def __init__(self, N, seed=0, vp=None, sp=None, cp=None, sm=None,
                 wind_kwargs=None, floor_kwargs=None, n_waypoints=7, estimator="ukf",
                 est_kwargs=None, k_true=None, k_range=None, mass_range=None, feed_truth=False, k_cal_err=0.1,
                 backend="numpy", floor_factory=None):
        self.N = N
        self.rng = np.random.default_rng(seed)
        self.vp = vp or VehicleParams()
        self.sp = sp or SensorParams()
        self.cp = cp or ControlParams()
        self.sm = sm or SimParams()
        self.dt = 1.0 / self.sp.rate
        self.wind_kwargs = dict(mean_speed=1.5, mean_dir=0.0, sigma_g=0.4, tau_w=4.0)
        if wind_kwargs:
            self.wind_kwargs.update(wind_kwargs)
        self.floor_kwargs = floor_kwargs or {}
        self.n_wp = n_waypoints
        self.estimator_kind = estimator
        self.est_kwargs = est_kwargs or {}
        self.k_true = k_true
        self.k_range = k_range
        self.mass_range = mass_range
        self.feed_truth = feed_truth
        self.k_cal_err = k_cal_err
        self.backend = backend
        self.floor_factory = floor_factory
        self.body = None
        self.reset()

    # ------------------------------------------------------------------
    def reset(self, wind_kwargs=None, waypoints=None):
        N, rng = self.N, self.rng
        vp, sp, cp, sm = self.vp, self.sp, self.cp, self.sm
        if wind_kwargs:
            self.wind_kwargs.update(wind_kwargs)
        # vehicle with randomised drag and mass if requested
        if self.k_true is not None:
            k = np.tile(np.asarray(self.k_true, float), (N, 1)) if np.ndim(self.k_true) == 1 else np.asarray(self.k_true, float)
        elif self.k_range is not None:
            kk = rng.uniform(self.k_range[0], self.k_range[1], N)
            aniso = rng.uniform(0.9, 1.1, N)
            k = np.stack([kk, kk * aniso, np.zeros(N)], axis=1)
        else:
            k = None
        mass = None if self.mass_range is None else rng.uniform(self.mass_range[0], self.mass_range[1], N)
        if self.backend == "mujoco":
            from .mujoco_sim import MujocoBody
            self.body = MujocoBody(N, vp, k_drag=k, mass=mass, dt=sm.dt_phys)
        else:
            self.body = RigidBody(N, vp, k_drag=k, mass=mass)
        self.wps = random_waypoints(N, self.n_wp, rng) if waypoints is None else np.asarray(waypoints, float)
        yaw0 = np.arctan2(self.wps[:, 1, 1] - self.wps[:, 0, 1], self.wps[:, 1, 0] - self.wps[:, 0, 0])
        p0 = np.concatenate([self.wps[:, 0], np.full((N, 1), sm.height)], axis=1)
        self.body.reset(p0, yaw0)
        wk = dict(self.wind_kwargs)
        if isinstance(wk.get("mean_dir", None), str) and wk["mean_dir"] == "random":
            wk["mean_dir"] = rng.uniform(-np.pi, np.pi, N)
        self.wind = Wind(N, rng, **wk)
        self.floor = self.floor_factory(N, rng) if self.floor_factory is not None else FloorMap(N, rng, **self.floor_kwargs)
        self.sens = Sensors(N, sp, rng, self.dt, yaw0=yaw0)
        self.ref = PathReference(self.wps, cp.speed, cp.ref_tau, sm.height)
        self.ctl = Controller(N, vp, cp, mass=self.body.m)
        self.probe = ProbeSignal(N, self.dt)
        if self.estimator_kind in ("ukf", "ukf_pos"):
            cls = PosWindUKF if self.estimator_kind == "ukf_pos" else WindUKF
            self.est = cls(N, self.dt, sp.acc_noise, **self.est_kwargs)
            # drag coefficient calibrated in still air to within k_cal_err (relative)
            k_cal = self.body.k[:, :2] * (1.0 + self.k_cal_err * rng.standard_normal((N, 1)))
            self.est.reset(p0=self.wps[:, 0], k0=k_cal)
            self.sens.k_resid = self.body.k[:, :2] - k_cal
            self.est.k_att = k_cal.copy() if (sp.att_drag_residual and sp.att_drag_modelled) else None
        elif self.estimator_kind == "inertial":
            self.est = InertialKF(N, self.dt, sp.acc_noise)
            self.est.reset(p0=self.wps[:, 0])
        else:
            self.est = None
        self.t = 0.0
        self.tick_count = 0
        self.in_dropout = np.zeros(N, dtype=bool)
        self.drop_start_err = np.zeros((N, 2))
        self.drop_start_err_c = np.zeros((N, 2))
        self.e_yaw = np.zeros((N, 2))          # odometry error due to heading-integration drift alone
        self.drop_count = np.zeros(N, dtype=int)
        self.drift_total = np.zeros(N)
        self.drift_total_corr = np.zeros(N)    # drift with the heading-integration share removed
        self.last_drift = np.zeros(N)
        self.drop_duration = np.zeros(N)
        self.dropout_events = []   # (env, t_start, t_end, drift)
        self.drop_t0 = np.zeros(N)
        # settled drift: position-error change from a dropout's start to SETTLE seconds after the flow returns
        # (or to the next dropout's start, or the end of the flight), so that a filter that keeps correcting
        # after reacquisition is credited; for a filter without position states it equals the drift above
        self.settle_e0 = np.zeros((N, 2))
        self.settle_pend = np.zeros(N, dtype=bool)
        self.settle_t = np.zeros(N)
        self.drift_settled_total = np.zeros(N)
        self.meas = None
        # first measurement so that the controller has something to act on
        self.meas = self.sens.measure(self.body, self.floor)

    # ------------------------------------------------------------------
    def tick(self):
        """Advance one sensor/estimator/control tick of dt seconds."""
        N, dt, sm = self.N, self.dt, self.sm
        body, wind, sens, ref, probe, ctl, est = self.body, self.wind, self.sens, self.ref, self.probe, self.ctl, self.est
        # physics
        for _ in range(sm.n_sub):
            body.step(sm.dt_phys, wind.value(), integrator=sm.integrator)
            wind.step(sm.dt_phys)
        self.t += dt
        self.tick_count += 1
        # sense
        v_air_b = mTv(quat_to_rot(body.q), body.v - wind.value()) if self.sp.att_drag_residual else None
        meas = sens.measure(body, self.floor, v_air_b=v_air_b)
        if self.sp.flow_sigma_from_squal:
            meas["flow_sigma"] = meas["flow_sigma_hat"]
        self.meas = meas
        # estimate
        if est is not None:
            est.step(meas)
        # reference and probe
        p_ref, v_ref, a_ref, course, course_rate = ref.step(dt)
        n_hat = np.stack([-np.sin(course), np.cos(course), np.zeros(N)], axis=1)
        U = est.unrecoverable() if (probe.needs_U() and hasattr(est, "unrecoverable")) else None
        psi_ref, psi_rate_ref, d, dd, ddd = probe.step(course, course_rate, n_hat, flow_valid=meas["flow_valid"], U=U)
        psi_rate_ref = np.clip(psi_rate_ref, -self.cp.yaw_rate_max, self.cp.yaw_rate_max)
        # state used by the controller
        R_true = quat_to_rot(body.q)
        if self.feed_truth or est is None:
            p_hat = body.p
            v_hat = body.v
            R_hat = R_true
            k_hat = body.k[:, :2]
            w_hat = wind.value2()
        else:
            p_hat = np.concatenate([est.p_hat, meas["height"][:, None]], axis=1)
            v_hat = np.concatenate([est.v, body.v[:, 2:3]], axis=1)   # vertical velocity assumed well estimated
            R_hat = meas["R_hat"]
            if self.estimator_kind in ("ukf", "ukf_pos"):
                k_hat, w_hat = est.k, est.w
            else:
                k_hat, w_hat = None, None
        T, tau = ctl.compute(p_hat, v_hat, R_hat, meas["gyro"], p_ref + d, v_ref + dd, a_ref + ddd,
                             psi_ref, psi_rate_ref, k_hat=k_hat, w_hat=w_hat)
        body.set_command(T, tau)
        # bookkeeping: dropouts and drift
        valid = meas["flow_valid"]
        e_p = (est.p_hat - body.p[:, :2]) if est is not None else np.zeros((N, 2))
        starting = (~valid) & (~self.in_dropout)
        ending = valid & self.in_dropout
        self.drop_start_err = np.where(starting[:, None], e_p, self.drop_start_err)
        self.drop_t0 = np.where(starting, self.t, self.drop_t0)
        drift = np.linalg.norm(e_p - self.drop_start_err, axis=1)
        self.last_drift = np.where(ending, drift, self.last_drift)
        self.drift_total += np.where(ending, drift, 0.0)
        # heading-integration share: the odometry frame is rotated by phi = psi_odom - yaw,
        # so a perfect velocity estimate would still accumulate int (R(phi) - I) v dt
        phi = wrap_angle(meas["psi_odom"] - meas["yaw_true"])
        cph, sph = np.cos(phi), np.sin(phi)
        vt = body.v[:, :2]
        self.e_yaw = self.e_yaw + dt * np.stack([cph * vt[:, 0] - sph * vt[:, 1] - vt[:, 0],
                                                 sph * vt[:, 0] + cph * vt[:, 1] - vt[:, 1]], axis=1)
        e_pc = e_p - self.e_yaw
        self.drop_start_err_c = np.where(starting[:, None], e_pc, self.drop_start_err_c)
        drift_c = np.linalg.norm(e_pc - self.drop_start_err_c, axis=1)
        self.drift_total_corr += np.where(ending, drift_c, 0.0)
        rec = self.settle_pend & (starting | (self.settle_t - dt <= 0))
        settled_now = np.where(rec, np.linalg.norm(e_p - self.settle_e0, axis=1), 0.0)
        self.drift_settled_total += settled_now
        self.settle_pend = self.settle_pend & ~rec
        self.settle_t = np.where(self.settle_pend, self.settle_t - dt, self.settle_t)
        self.settle_e0 = np.where(starting[:, None], e_p, self.settle_e0)
        self.settle_pend = self.settle_pend | ending
        self.settle_t = np.where(ending, self.SETTLE, self.settle_t)
        self.drop_count += ending.astype(int)
        self.drop_duration += (~valid) * dt
        self.in_dropout = ~valid
        # outputs
        roll, pitch, yaw = rot_to_euler(R_true)
        w_true = wind.value2()
        out = dict(
            t=self.t,
            pos_err_true=np.linalg.norm((body.p - p_ref)[:, :2], axis=1),       # true path error (incl. probe offset)
            est_err=np.linalg.norm(e_p, axis=1),
            e_p=e_p,
            flow_valid=valid,
            squal=meas["squal"],
            yaw_dev=wrap_angle(yaw - course),
            yaw_rate=body.om[:, 2],
            tilt=np.hypot(roll, pitch),
            course=course,
            w_true=w_true,
            v_true=body.v[:, :2],
            A=probe.A.copy(), omega=probe.omega.copy(), dv=probe.dv.copy(),
            drift_ending=np.where(ending, drift, 0.0),
            drift_ending_corr=np.where(ending, drift_c, 0.0),
            drift_settled_ending=settled_now,
            e_p_corr=e_pc,
            ending=ending, starting=starting,
            p_true=body.p[:, :2].copy(),
            p_ref=p_ref[:, :2].copy(),
            thrust=body.T.copy(),
            yaw_true=yaw,
            acc=meas["acc"].copy(),
            v_b=mTv(R_true, body.v)[:, :2],
            squal_true=meas["qtex"],
        )
        if est is not None and self.estimator_kind in ("ukf", "ukf_pos"):
            out["w_hat"] = est.w.copy()
            out["w_err"] = np.linalg.norm(est.w - w_true, axis=1)
            out["dir_err"] = wrap_angle(np.arctan2(est.w[:, 1], est.w[:, 0]) - np.arctan2(w_true[:, 1], w_true[:, 0]))
            out["k_hat"] = est.k.copy()
            out["b_hat"] = est.b.copy()
            out["b_true"] = sens.b_acc.copy()
            out["v_err"] = np.linalg.norm(est.v - body.v[:, :2], axis=1)
            out["Pw"] = est.Pw()
            out["Pb"] = est.Pb()
            out["Pk"] = est.Pk()
            out["Pdr"] = est.dead_reckoning_velocity_var()
            out["Pv"] = 0.5 * (est.P[:, 0, 0] + est.P[:, 1, 1])
            out["e_hat"] = est.e.copy() if hasattr(est, "e") else None
        elif est is not None:
            out["v_err"] = np.linalg.norm(est.v - body.v[:, :2], axis=1)
        return out

    def run(self, T, keys=None, A=None, omega=None, dv=None, callback=None):
        """Run for T seconds with fixed probe commands; return stacked logs."""
        if A is not None or omega is not None or dv is not None:
            self.probe.command(A=None if A is None else np.full(self.N, A),
                               omega=None if omega is None else np.full(self.N, omega),
                               dv=None if dv is None else np.full(self.N, dv))
        n = int(round(T / self.dt))
        logs = {}
        for i in range(n):
            out = self.tick()
            if callback is not None:
                callback(self, out)
            for k_, v_ in out.items():
                if keys is None or k_ in keys:
                    logs.setdefault(k_, []).append(v_)
        return {k_: np.asarray(v_) for k_, v_ in logs.items()}
