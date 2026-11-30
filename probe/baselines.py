"""Probe policies that map the environment's belief to (A, omega, dv).

never      : A = 0, dv = 0 (passive filter, Parrot-style)
always     : fixed A, f, dv
threshold  : probe with fixed A when the predicted dead-reckoning velocity
             std exceeds theta (covariance-gated, AI-KF style)
analytic   : priced rule; minimise over a candidate grid
             c_h A^2/2 + c_f (A omega)^2 / (2 omega_c^2) + c_e dv^2
             + lam * h_eff * T_d^2 * P_dr(A, omega, dv)
             where P_dr is the dead-reckoning velocity variance predicted
             after probing for a horizon H with the closed-form information
             rates (wind and bias from 1 - rho^2 of the dither over H, drag
             from the lateral excursion), and h_eff = h0 + (1 - h0) h with h
             the dropout hazard read from the flow quality.
"""
import numpy as np


class Never:
    name = "never"

    def __call__(self, env):
        N = env.N
        return np.zeros(N), np.full(N, 2 * np.pi * 0.5), np.zeros(N)


class Always:
    name = "always"

    def __init__(self, A_deg=45.0, f=0.5, dv=0.0):
        self.A, self.om, self.dv = np.radians(A_deg), 2 * np.pi * f, dv

    def __call__(self, env):
        N = env.N
        return np.full(N, self.A), np.full(N, self.om), np.full(N, self.dv)


class DropoutDither:
    """Control for the carouselling role: no probing while the optic flow is valid, a fixed dither
    of amplitude A_deg (at the fastest feasible frequency) only while it is out."""
    name = "dropdither"

    def __init__(self, A_deg=120.0):
        self.A_d = np.radians(A_deg)

    def __call__(self, env):
        valid = env.last_out["flow_valid"]
        A = np.where(valid, 0.0, self.A_d)
        om = np.minimum(np.minimum(2 * np.pi * 0.5, env.yaw_rate_cap / max(self.A_d, 1e-6)), np.sqrt(env.yaw_acc_cap / max(self.A_d, 1e-6)))
        om = float(np.clip(om, env.om_min, env.om_max))
        return A, np.full(env.N, om), np.zeros(env.N)


class GatedCarousel:
    """Gated carouselling: no probing while the optic flow is valid; in a dropout, hold the course until a gate
    opens, then dither with amplitude A_deg at tick rate (ProbeSignal's dropout carousel).
    Time gate: the dropout has lasted T_on seconds. Recoverability gate (theta not None, needs PosWindUKF): the
    filter's unrecoverable position variance tr(P_pp - P_pv P_vv^-1 P_vp) has grown by theta (m^2) since the
    dropout began. With T_on = 0 and theta = None the carousel starts at the first tick of every dropout."""
    name = "gated"

    def __init__(self, A_deg=120.0, T_on=0.0, theta=None):
        self.A_d, self.T_on = np.radians(A_deg), T_on
        self.theta = -np.inf if theta is None else theta

    def __call__(self, env):
        N, p = env.N, env.sim.probe
        p.car_A = np.full(N, self.A_d)
        p.car_Ton = np.full(N, self.T_on)
        p.car_theta = np.full(N, self.theta)
        return np.zeros(N), np.full(N, 2 * np.pi * 0.5), np.zeros(N)


class ShapedCarousel:
    """Shaped dropout carousels derived from the carousel theory (Section 'The optimal carousel'):
    mode 1, 'spin': uniform yaw rotation at the yaw-rate cap for the whole dropout (optimal under a yaw-rate
    budget, Theorem 1); mode 2, 'recip': reciprocating full turns (course -> +pi -> -pi -> ...) at the cap, the
    balanced carousel with bounded net rotation. No parameter is tuned: the rate is the vehicle's cap.
    Optional time gate T_on as in GatedCarousel."""
    name = "shaped"

    def __init__(self, mode="spin", T_on=0.0, span_deg=180.0):
        self.mode = {"spin": 1, "recip": 2}[mode]
        self.T_on = T_on
        self.span = np.radians(span_deg)

    def __call__(self, env):
        N, p = env.N, env.sim.probe
        p.car_A = np.full(N, np.pi)
        p.car_mode = np.full(N, self.mode)
        p.car_span = np.full(N, self.span)
        p.car_Ton = np.full(N, self.T_on)
        p.car_theta = np.full(N, -np.inf)
        return np.zeros(N), np.full(N, 2 * np.pi * 0.5), np.zeros(N)


class Threshold:
    name = "threshold"

    def __init__(self, theta=0.3, A_deg=45.0, f=0.5, dv=0.0, hysteresis=0.8):
        self.theta, self.A, self.om, self.dv, self.hys = theta, np.radians(A_deg), 2 * np.pi * f, dv, hysteresis
        self.on = None

    def __call__(self, env):
        s = np.sqrt(env.sim.est.dead_reckoning_velocity_var())
        if self.on is None or len(self.on) != env.N or env.step_i == 0:
            self.on = np.zeros(env.N, bool)
        self.on = np.where(self.on, s > self.hys * self.theta, s > self.theta)
        A = np.where(self.on, self.A, 0.0)
        return A, np.full(env.N, self.om), np.full(env.N, self.dv)


class AnalyticRule:
    name = "analytic"

    def __init__(self, lam=1.0, h0=0.05, T_d=2.0, H=2.0, A_grid=None, f_grid=(0.25, 0.5, 1.0), dv_grid=(0.0, 0.15, 0.3),
                 dt=0.01, flow_aware=False):
        self.lam, self.h0, self.T_d, self.H = lam, h0, T_d, H
        # flow_aware: a dither carries wind information only while optic flow measures the
        # velocity (the sufficient statistic is acc + k flow); during a dropout it buys nothing
        self.flow_aware = flow_aware
        A_grid = np.radians([0, 15, 30, 45, 60, 75, 90, 120]) if A_grid is None else np.asarray(A_grid, float)
        AA, FF, DD = np.meshgrid(A_grid, 2 * np.pi * np.asarray(f_grid), np.asarray(dv_grid), indexing="ij")
        self.A, self.om, self.dv = AA.ravel(), FF.ravel(), DD.ravel()
        # 1 - rho^2 of the dither over the horizon H (numerical, exact for partial periods)
        t = np.arange(0.0, H, dt)
        rho = np.abs(np.mean(np.exp(1j * self.A[:, None] * np.sin(self.om[:, None] * t[None, :])), axis=1))
        self.info_frac = 1.0 - rho ** 2                          # (C,)
        self.dt = dt
        self.C = len(self.A)

    def __call__(self, env):
        est, N = env.sim.est, env.N
        w = env.weights
        k = np.maximum(np.abs(est.k).mean(axis=1), 0.05)                       # (N,)
        sig_eff2 = env.sim.sp.acc_noise ** 2 + k ** 2 * env.sigma_f0 ** 2
        Pw, Pb, Pk = est.Pw(), est.Pb(), est.Pk()
        v_air2 = np.sum((est.v - est.w) ** 2, axis=1)
        h = env.hazard(env.last_out["squal"])
        h_eff = self.h0 + (1.0 - self.h0) * h
        # information gained over the horizon for each candidate
        n_samples = self.H / self.dt
        r_w = k[:, None] ** 2 * self.info_frac[None, :] * n_samples / sig_eff2[:, None]    # (N, C)
        r_b = self.info_frac[None, :] * n_samples / sig_eff2[:, None]
        r_k = 0.5 * self.dv[None, :] ** 2 * n_samples / sig_eff2[:, None]
        if self.flow_aware:
            valid = env.last_out["flow_valid"].astype(float)[:, None]
            r_w, r_b, r_k = r_w * valid, r_b * valid, r_k * valid
        Pw_n = 1.0 / (1.0 / Pw[:, None] + r_w)
        Pb_n = 1.0 / (1.0 / Pb[:, None] + r_b)
        Pk_n = 1.0 / (1.0 / Pk[:, None] + r_k)
        P_dr = Pw_n + Pb_n / k[:, None] ** 2 + v_air2[:, None] * Pk_n / k[:, None] ** 2
        price = (w["c_h"] * 0.5 * self.A ** 2 + w["c_f"] * 0.5 * (self.A * self.om / env.om_c) ** 2 + w["c_e"] * self.dv ** 2)
        J = price[None, :] + self.lam * (h_eff * self.T_d ** 2)[:, None] * P_dr
        # feasibility (yaw authority and flow yaw-rate cap)
        feas = (self.A <= env.yaw_acc_cap / self.om ** 2) & (self.A * self.om <= env.yaw_rate_cap) & \
               (self.om >= env.om_min - 1e-9) & (self.om <= env.om_max + 1e-9)
        J = np.where(feas[None, :], J, np.inf)
        best = np.argmin(J, axis=1)
        return self.A[best], self.om[best], self.dv[best]


class AnalyticRuleFull:
    """Priced rule with the full (w, b, k) covariance and the expected heading
    change. The dead-reckoning velocity error at heading psi' is
        dv = dw + R(psi') db / k - R(psi') diag(v_air,b) dk / k,
    so its variance is u^T P u with u built from R(psi'); the wind-bias
    cross-covariance (correlation -rho after a dither) makes the error small
    at the heading where the data were taken and large after a turn. The
    candidate probe's information on (w, b) over the horizon H is
        (n / sigma_eff^2) [[k^2 I, k rho R(psi0)], [k rho R(psi0)^T, I]]
    with rho the mean resultant length of the dither over H, plus the
    lateral-excursion information on the lateral drag coefficient. The value
    mixes the straight-ahead and post-turn variances with the probability that
    the next turn falls inside the dropout horizon."""
    name = "analytic_full"

    def __init__(self, lam=30.0, h0=0.05, T_d=2.0, H=2.0, A_grid=None, f_grid=(0.25, 0.5, 1.0), dv_grid=(0.0, 0.15, 0.3),
                 dt=0.01, flow_aware=True):
        self.lam, self.h0, self.T_d, self.H, self.dt = lam, h0, T_d, H, dt
        self.flow_aware = flow_aware
        A_grid = np.radians([0, 15, 30, 45, 60, 75, 90, 120]) if A_grid is None else np.asarray(A_grid, float)
        AA, FF, DD = np.meshgrid(A_grid, 2 * np.pi * np.asarray(f_grid), np.asarray(dv_grid), indexing="ij")
        self.A, self.om, self.dv = AA.ravel(), FF.ravel(), DD.ravel()
        from scipy.special import j0
        # whole-period (time-averaged) mean resultant length: the information
        # rate that counts, independent of the phase at the decision instant
        self.rho = np.abs(j0(self.A))             # (C,)
        self.C = len(self.A)
        # reduction from the 14-state filter to (w, b, k): w = wm + g
        T = np.zeros((6, 14))
        T[0:2, 2:4] = np.eye(2); T[0:2, 4:6] = np.eye(2)      # w
        T[2:4, 8:10] = np.eye(2)                              # b
        T[4:6, 6:8] = np.eye(2)                               # k
        self.T = T

    @staticmethod
    def _rot(psi):
        c, s = np.cos(psi), np.sin(psi)
        R = np.zeros(psi.shape + (2, 2))
        R[..., 0, 0] = c; R[..., 0, 1] = -s; R[..., 1, 0] = s; R[..., 1, 1] = c
        return R

    def _U(self, psi, k, v_air_b):
        """u matrix (N, 2, 6) mapping (dw, db, dk) to the velocity error at heading psi."""
        N = psi.shape[0]
        R = self._rot(psi)
        U = np.zeros((N, 2, 6))
        U[:, :, 0:2] = np.eye(2)[None]
        U[:, :, 2:4] = R / k[:, None, None]
        U[:, :, 4:6] = -R * v_air_b[:, None, :] / k[:, None, None]
        return U

    def __call__(self, env):
        est, N = env.sim.est, env.N
        w = env.weights
        k = np.maximum(np.abs(est.k).mean(axis=1), 0.05)
        sig_eff2 = env.sim.sp.acc_noise ** 2 + k ** 2 * env.sigma_f0 ** 2
        P6 = np.einsum("ij,njk,lk->nil", self.T, est.P[:, :14, :14], self.T)                 # (N, 6, 6)
        course = env.last_out["course"]
        Rc = self._rot(course)                                                    # (N, 2, 2)
        v_air_b = np.einsum("nji,nj->ni", Rc, est.v - est.w)                      # body-frame airspeed
        n = self.H / self.dt
        # information of each candidate on (w, b, k)
        I = np.zeros((N, self.C, 6, 6))
        kk = (k ** 2 * n / sig_eff2)[:, None]
        I[:, :, 0, 0] = kk; I[:, :, 1, 1] = kk
        I[:, :, 2, 2] = (n / sig_eff2)[:, None]; I[:, :, 3, 3] = (n / sig_eff2)[:, None]
        cross = (k * n / sig_eff2)[:, None, None, None] * self.rho[None, :, None, None] * Rc[:, None, :, :]   # k rho R(psi0)
        I[:, :, 0:2, 2:4] = cross
        I[:, :, 2:4, 0:2] = np.swapaxes(cross, 2, 3)
        I[:, :, 5, 5] = (0.5 * self.dv[None, :] ** 2 * n / sig_eff2[:, None])    # lateral excursion -> lateral drag axis
        if self.flow_aware:
            I = I * env.last_out["flow_valid"].astype(float)[:, None, None, None]
        Pinv = np.linalg.inv(P6 + 1e-12 * np.eye(6))
        Pp = np.linalg.inv(Pinv[:, None] + I)                                     # (N, C, 6, 6)
        # dead-reckoning variance straight ahead and after the next turn
        theta = env.next_turn_angle()
        U0 = self._U(course, k, v_air_b)
        U1 = self._U(course + theta, k, v_air_b)
        P0 = 0.5 * np.einsum("nai,ncij,naj->nc", U0, Pp, U0)
        P1 = 0.5 * np.einsum("nai,ncij,naj->nc", U1, Pp, U1)
        d_turn = env.sim.ref.dist_to_next_turn()
        p_turn = np.clip(1.0 - d_turn / (env.speed * (self.H + self.T_d)), 0.0, 1.0)
        P_dr = (1 - p_turn)[:, None] * P0 + p_turn[:, None] * P1
        h = env.hazard(env.last_out["squal"])
        h_eff = self.h0 + (1.0 - self.h0) * h
        price = (w["c_h"] * 0.5 * self.A ** 2 + w["c_f"] * 0.5 * (self.A * self.om / env.om_c) ** 2 + w["c_e"] * self.dv ** 2)
        J = price[None, :] + self.lam * (h_eff * self.T_d ** 2)[:, None] * P_dr
        feas = (self.A <= env.yaw_acc_cap / self.om ** 2) & (self.A * self.om <= env.yaw_rate_cap) & \
               (self.om >= env.om_min - 1e-9) & (self.om <= env.om_max + 1e-9)
        J = np.where(feas[None, :], J, np.inf)
        best = np.argmin(J, axis=1)
        return self.A[best], self.om[best], self.dv[best]


def make_policy(name, **kw):
    return {"never": Never, "always": Always, "threshold": Threshold, "analytic": AnalyticRule,
            "analytic_full": AnalyticRuleFull, "gated": GatedCarousel}[name](**kw)
