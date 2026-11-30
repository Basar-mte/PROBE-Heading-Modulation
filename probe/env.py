"""Priced-probing task environment (vectorised, fixed-length episodes).

Task: GPS-denied waypoint navigation at 1 m height, nose forward, with
optic-flow dropouts caused by low-texture floor patches. Every decision_dt
seconds the policy chooses the probe (dither amplitude A, dither frequency
omega, lateral excursion dv), either as residuals on an analytic rule or as
absolute values. The controller flies on the odometry, so dead-reckoning
drift during a dropout becomes a lasting path error.

Reward per decision (negative price of looking plus task error):
  r = -(c_h <yaw_dev^2> + c_f <(yaw_rate/omega_c)^2> + c_e <dv^2> + c_t <path_err^2>) * decision_dt
Constraint cost per decision: drift (m) accumulated over dropouts that end in
this decision interval. The Lagrangian learner trades r against E[sum cost].
"""
import numpy as np
from .sim import Simulation
from .reference import random_waypoints
from .mathutil import wrap_angle

OBS_NAMES = [
    "w_along", "w_cross",                       # 0-1 wind estimate in the course frame (m/s)/3
    "sPw", "sPwm", "sPb_k", "sPdr", "k_hat", "sPk",   # 2-7 belief uncertainty
    "squal", "squal_trend", "in_drop", "hazard", "t_drop",   # 8-12 flow quality / hazard
    "d_turn", "turn_ang", "course_rate", "t_since_turn",     # 13-16 path context
    "A_cur", "om_cur", "dv_cur",                # 17-19 current probe
    "speed", "dw_rate", "t_frac",               # 20-22
    "rule_A", "rule_om", "rule_dv",             # 23-25 analytic rule suggestion
]
UNC_IDX = [2, 3, 4, 5, 7]
HAZ_IDX = [8, 9, 10, 11, 12]
RULE_IDX = [23, 24, 25]


class ProbeEnv:
    def __init__(self, N, seed=0, decision_dt=0.5, T_ep=60.0, weights=None, obs_mode="full",
                 action_mode="residual", rule=None, A_max=2.1, dv_max=0.3, f_range=(0.25, 1.0),
                 yaw_rate_cap=4.0, yaw_acc_cap=20.0, domain=None, est_kwargs=None, floor_kwargs=None,
                 estimator="ukf", k_range=(0.2, 0.45), T_d=2.0, path_kwargs=None, environment=None, backend="numpy"):
        self.N = N
        self.rng = np.random.default_rng(seed)
        self.decision_dt = decision_dt
        self.T_ep = T_ep
        self.weights = dict(c_h=1.0, c_f=0.3, c_e=2.0, c_t=1.0)
        if weights:
            self.weights.update(weights)
        self.obs_mode = obs_mode
        self.action_mode = action_mode
        self.rule = rule
        self.A_max, self.dv_max = A_max, dv_max
        self.om_min, self.om_max = 2 * np.pi * f_range[0], 2 * np.pi * f_range[1]
        self.yaw_rate_cap, self.yaw_acc_cap = yaw_rate_cap, yaw_acc_cap
        self.T_d = T_d
        self.path_kwargs = dict(box=8.0, min_seg=3.0)
        if path_kwargs:
            self.path_kwargs.update(path_kwargs)
        self.domain = dict(speed=(0.3, 3.0), sigma_g=(0.05, 0.6), tau_w=(1.0, 16.0), p_step=0.3,
                           step_ang=(np.radians(45), np.radians(135)), dir=(-np.pi, np.pi))
        self.spec = None
        floor_factory = None
        if environment is not None:
            from .environments import ENVIRONMENTS, make_field
            self.spec = ENVIRONMENTS[environment]
            self.domain.update(self.spec.wind)
            floor_factory = lambda n, rng, spec=self.spec: make_field(n, rng, spec)
        if domain:
            self.domain.update(domain)
        fk = dict(box=8.0, n_patches=(2, 5), radius=(0.6, 4.0), depth=(0.75, 1.0))
        if floor_kwargs:
            fk.update(floor_kwargs)
        self.sim = Simulation(N, seed=seed + 1000, k_range=k_range, est_kwargs=est_kwargs, floor_kwargs=fk,
                              estimator=estimator, backend=backend, floor_factory=floor_factory)
        self.dt = self.sim.dt
        self.n_ticks = int(round(decision_dt / self.dt))
        self.n_steps = int(round(T_ep / decision_dt))
        self.obs_dim = len(OBS_NAMES)
        self.act_dim = 3
        self.speed = self.sim.cp.speed
        self.sigma_f0 = self.sim.sp.flow_noise
        self.om_c = self.sim.sp.flow_yaw_rate_c
        self.last_out = None

    # ------------------------------------------------------------------
    def sample_domain(self):
        N, rng, d = self.N, self.rng, self.domain
        wk = dict(
            mean_speed=rng.uniform(*d["speed"], N),
            mean_dir=rng.uniform(d["dir"][0], d["dir"][1], N),
            sigma_g=rng.uniform(*d["sigma_g"], N),
            tau_w=np.exp(rng.uniform(np.log(d["tau_w"][0]), np.log(d["tau_w"][1]), N)),
        )
        do_step = rng.uniform(size=N) < d["p_step"]
        wk["step_time"] = np.where(do_step, rng.uniform(min(8.0, 0.4 * self.T_ep), max(self.T_ep - 10.0, 0.5 * self.T_ep), N), -1.0)
        wk["step_angle"] = rng.uniform(*d["step_ang"], N) * rng.choice([-1.0, 1.0], N)
        return wk

    def reset(self, wind_kwargs=None, waypoints=None):
        N = self.N
        wk = self.sample_domain() if wind_kwargs is None else wind_kwargs
        if waypoints is None:
            if self.spec is not None:
                waypoints = self.spec.waypoints(N, self.rng, min_total=self.T_ep * self.speed + 4.0)
            else:
                waypoints = random_waypoints(N, 6, self.rng, min_total=self.T_ep * self.speed + 4.0, **self.path_kwargs)
        self.sim.reset(wind_kwargs=wk, waypoints=waypoints)
        self.sim.probe.reset()
        self.step_i = 0
        self.squal_hist = []
        self.w_hist = []
        self.t_since_turn = np.zeros(N)
        self.t_in_drop = np.zeros(N)
        self.acc = dict(yaw2=np.zeros(N), flow=np.zeros(N), dv2=np.zeros(N), perr2=np.zeros(N), drift=np.zeros(N), drift_corr=np.zeros(N),
                        drift_settled=np.zeros(N),
                        drop_ticks=np.zeros(N), w_err=np.zeros(N), probe_ticks=np.zeros(N), ticks=0,
                        n_drop=np.zeros(N), est_err_end=np.zeros(N), dir_err2=np.zeros(N))
        self.A_log, self.dv_log, self.haz_log = [], [], []
        self.last_out = self.sim.tick()
        self._update_trackers(self.last_out, first=True)
        return self._obs()

    # ------------------------------------------------------------------
    def project(self, A, om, dv):
        om = np.clip(om, self.om_min, self.om_max)
        A_cap = np.minimum(self.A_max, np.minimum(self.yaw_acc_cap / om ** 2, self.yaw_rate_cap / om))
        A = np.clip(A, 0.0, A_cap)
        dv = np.clip(dv, 0.0, self.dv_max)
        return A, om, dv

    def _decode(self, action):
        A_r, om_r, dv_r = self.rule_cmd
        if self.action_mode == "rule":
            return A_r, om_r, dv_r
        a = np.clip(np.asarray(action, float), -1.0, 1.0)
        if self.action_mode == "residual":
            A = A_r + 0.6 * a[:, 0]
            om = om_r * np.exp(0.7 * a[:, 1])
            dv = dv_r + 0.15 * a[:, 2]
        elif self.action_mode == "absolute":
            A = 0.5 * (a[:, 0] + 1.0) * self.A_max
            om = np.exp(np.log(self.om_min) + 0.5 * (a[:, 1] + 1.0) * (np.log(self.om_max) - np.log(self.om_min)))
            dv = 0.5 * (a[:, 2] + 1.0) * self.dv_max
        else:
            raise ValueError(self.action_mode)
        return self.project(A, om, dv)

    def step(self, action):
        N, w = self.N, self.weights
        A, om, dv = self._decode(action)
        self.sim.probe.command(A=A, omega=om, dv=dv)
        yaw2 = np.zeros(N); flow = np.zeros(N); dv2 = np.zeros(N); perr2 = np.zeros(N); drift = np.zeros(N); drift_c = np.zeros(N)
        drop = np.zeros(N); w_err = np.zeros(N); dir2 = np.zeros(N); nd = np.zeros(N); dset = np.zeros(N)
        for _ in range(self.n_ticks):
            out = self.sim.tick()
            yaw2 += out["yaw_dev"] ** 2
            flow += (out["yaw_rate"] / self.om_c) ** 2
            dv2 += out["dv"] ** 2
            perr2 += out["pos_err_true"] ** 2
            drift += out["drift_ending"]
            drift_c += out["drift_ending_corr"]
            dset += out["drift_settled_ending"]
            drop += (~out["flow_valid"]).astype(float)
            nd += out["ending"].astype(float)
            w_err += out.get("w_err", 0.0)
            dir2 += out.get("dir_err", 0.0) ** 2
        n = self.n_ticks
        self.last_out = out
        reward = -(w["c_h"] * yaw2 / n + w["c_f"] * flow / n + w["c_e"] * dv2 / n + w["c_t"] * perr2 / n) * self.decision_dt
        # dropouts still open when the episode ends are charged to the last step
        if self.step_i + 1 >= self.n_steps:
            drift = drift + np.where(self.sim.in_dropout, np.linalg.norm(out["e_p"] - self.sim.drop_start_err, axis=1), 0.0)
            drift_c = drift_c + np.where(self.sim.in_dropout, np.linalg.norm(out["e_p_corr"] - self.sim.drop_start_err_c, axis=1), 0.0)
            dset = dset + np.where(self.sim.in_dropout | self.sim.settle_pend, np.linalg.norm(out["e_p"] - self.sim.settle_e0, axis=1), 0.0)
        cost = drift
        a = self.acc
        a["yaw2"] += yaw2; a["flow"] += flow; a["dv2"] += dv2; a["perr2"] += perr2; a["drift"] += drift; a["drift_corr"] += drift_c; a["drift_settled"] += dset
        a["drop_ticks"] += drop; a["w_err"] += w_err; a["dir_err2"] += dir2; a["n_drop"] += nd
        a["probe_ticks"] += (A > 0.1) * n; a["ticks"] += n
        self.A_log.append(A.copy()); self.dv_log.append(dv.copy())
        self.step_i += 1
        done = self.step_i >= self.n_steps
        self._update_trackers(out)
        obs = self._obs()
        info = {}
        if done:
            # drift of dropouts still open at the end
            # (open dropouts were already charged to the last step's drift and cost)
            T = a["ticks"]
            info["episode"] = dict(
                yaw_dev_rms_deg=np.degrees(np.sqrt(a["yaw2"] / T)),
                flow_deg=a["flow"] / T,
                dv_rms=np.sqrt(a["dv2"] / T),
                path_rms=np.sqrt(a["perr2"] / T),
                drift_total=a["drift"].copy(),
                drift_corr_total=a["drift_corr"].copy(),
                drift_settled=a["drift_settled"].copy(),
                n_drop=a["n_drop"].copy(),
                drop_time=a["drop_ticks"] * self.dt,
                w_err_mean=a["w_err"] / T,
                dir_err_rms_deg=np.degrees(np.sqrt(a["dir_err2"] / T)),
                est_err_end=out["est_err"].copy(),
                frac_probing=a["probe_ticks"] / T,
                probe_cost=(w["c_h"] * a["yaw2"] + w["c_f"] * a["flow"] + w["c_e"] * a["dv2"]) / T,
                task_cost=w["c_t"] * a["perr2"] / T,
                A_mean=np.mean(np.asarray(self.A_log), axis=0),
            )
        return obs, reward, cost, done, info

    # ------------------------------------------------------------------
    def _update_trackers(self, out, first=False):
        dt = self.decision_dt
        self.squal_hist.append(out["squal"].copy())
        if len(self.squal_hist) > 3:
            self.squal_hist.pop(0)
        if "w_hat" in out:
            self.w_hist.append(out["w_hat"].copy())
            if len(self.w_hist) > 5:
                self.w_hist.pop(0)
        turning = np.abs(out["course"] - getattr(self, "_last_course", out["course"])) > 0.15 * dt if not first else np.zeros(self.N, bool)
        self._last_course = out["course"].copy()
        self.t_since_turn = np.where(turning, 0.0, self.t_since_turn + dt)
        self.t_in_drop = np.where(out["flow_valid"], 0.0, self.t_in_drop + dt)

    def hazard(self, squal):
        return np.clip((0.70 - squal) / 0.35, 0.0, 1.0)

    def _obs(self):
        sim, out, N = self.sim, self.last_out, self.N
        est = sim.est
        obs = np.zeros((N, self.obs_dim))
        course = out["course"]
        c, s = np.cos(course), np.sin(course)
        if hasattr(est, "w"):
            w_hat = est.w
            obs[:, 0] = (c * w_hat[:, 0] + s * w_hat[:, 1]) / 3.0
            obs[:, 1] = (-s * w_hat[:, 0] + c * w_hat[:, 1]) / 3.0
            k = np.maximum(np.abs(est.k).mean(axis=1), 0.05)
            obs[:, 2] = np.sqrt(est.Pw()) / 1.0
            obs[:, 3] = np.sqrt(est.Pwm()) / 1.0
            obs[:, 4] = np.sqrt(est.Pb()) / k / 1.0
            obs[:, 5] = np.sqrt(est.dead_reckoning_velocity_var()) / 1.0
            obs[:, 6] = k
            obs[:, 7] = np.sqrt(est.Pk()) / 0.1
        squal = out["squal"]
        obs[:, 8] = squal
        obs[:, 9] = (squal - self.squal_hist[0]) if len(self.squal_hist) else 0.0
        obs[:, 10] = (~out["flow_valid"]).astype(float)
        obs[:, 11] = self.hazard(squal)
        obs[:, 12] = self.t_in_drop / 2.0
        obs[:, 13] = np.minimum(sim.ref.dist_to_next_turn(), 10.0) / 5.0
        obs[:, 14] = self.next_turn_angle() / np.pi
        obs[:, 15] = sim.ref.course_rate / 2.0
        obs[:, 16] = np.minimum(self.t_since_turn, 20.0) / 10.0
        obs[:, 17] = sim.probe.A / self.A_max
        obs[:, 18] = np.log(sim.probe.omega / self.om_min) / np.log(self.om_max / self.om_min)
        obs[:, 19] = sim.probe.dv / self.dv_max
        obs[:, 20] = np.linalg.norm(est.v, axis=1) if hasattr(est, "v") else 0.0
        if len(self.w_hist) >= 2:
            obs[:, 21] = np.linalg.norm(self.w_hist[-1] - self.w_hist[0], axis=1) / (len(self.w_hist) - 1) / self.decision_dt
        obs[:, 22] = self.step_i / self.n_steps
        # analytic rule suggestion (also the base of the residual action)
        if self.rule is not None:
            A_r, om_r, dv_r = self.rule(self)
        else:
            A_r, om_r, dv_r = np.zeros(N), np.full(N, 2 * np.pi * 0.5), np.zeros(N)
        A_r, om_r, dv_r = self.project(A_r, om_r, dv_r)
        self.rule_cmd = (A_r, om_r, dv_r)
        obs[:, 23] = A_r / self.A_max
        obs[:, 24] = np.log(om_r / self.om_min) / np.log(self.om_max / self.om_min)
        obs[:, 25] = dv_r / self.dv_max
        if self.obs_mode == "mean_only":
            obs[:, UNC_IDX] = 0.0
        elif self.obs_mode == "no_hazard":
            obs[:, HAZ_IDX] = 0.0
        elif self.obs_mode == "no_rule":
            obs[:, RULE_IDX] = 0.0
        return obs

    def next_turn_angle(self):
        ref = self.sim.ref
        j = ref.segment_index()
        j2 = np.minimum(j + 1, ref.M - 2)
        d0 = ref.seg_dir[ref.idx, j]
        d1 = ref.seg_dir[ref.idx, j2]
        ang = np.arctan2(d0[:, 0] * d1[:, 1] - d0[:, 1] * d1[:, 0], np.sum(d0 * d1, axis=1))
        return np.where(j2 > j, np.abs(ang), 0.0)
