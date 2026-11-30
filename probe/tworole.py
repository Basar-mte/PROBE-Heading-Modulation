"""Two-role probing: the dither before a dropout buys information (wind-bias separation),
the dither during a dropout carousels the body-fixed errors. Both are priced from the
filter's covariance with one model.

Dead-reckoning velocity error during a dropout at mean heading psi', with R_bar the mean of
R(psi(t)) over the dropout (R_bar = rho_d R(psi') for a dither of mean resultant rho_d):

    dv = dw + R_bar (db + w_e de - diag(v_air,b) dk) / k

so with x = (w, b, k, e) and U(rho_d) = U0 + rho_d U1, U0 = [I 0 0 0],
U1 = [0, R/k, -R diag(v_air)/k, w_e R/k], the per-axis variance is the quadratic

    Var(rho_d) = a + b rho_d + c rho_d^2,  a = tr(U0 P U0^T)/2, b = tr(U0 P U1^T), c = tr(U1 P U1^T)/2.

The wind-bias cross-covariance (correlation -rho after a dither, Proposition 1) enters through b;
it is what makes the split worthless on a straight segment and valuable across a turn (psi' turns,
R and therefore b change sign structure). The unconstrained minimiser is rho_d* = -b / (2c).

Decision, every step:
  flow valid:   choose the pre-dropout probe (A, omega, dv) minimising
                price + mu h_eff E_turn[ min_{A_d} ( c_h A_d^2/2 / (mu T_d^2) ... ) ]
                i.e. its information is evaluated assuming the best carouselling dither later;
  flow invalid: choose the carouselling amplitude A_d minimising c_h A_d^2/2 + mu T_d^2 Var(J0(A_d)).
"""
import numpy as np
from scipy.special import j0


def _rot(psi):
    c, s = np.cos(psi), np.sin(psi)
    R = np.zeros(psi.shape + (2, 2))
    R[..., 0, 0] = c; R[..., 0, 1] = -s; R[..., 1, 0] = s; R[..., 1, 1] = c
    return R


class ReferenceAwareRule:
    """Probing priced with the full (w, b, k, e) covariance and the velocity reference available now.

    A dither buys wind-bias information at the rate k^2 (1 - rho^2) / (sigma_a^2 + k^2 sigma_ref^2) per
    sample, where sigma_ref is the uncertainty of the velocity reference: the optic flow while it is valid,
    the filter's inertially propagated velocity (its own P_vv, grown over the horizon) during a dropout.
    During a dropout the dither also rotates the heading while the vehicle dead-reckons, which scales the
    body-frame part of the dead-reckoning error by rho_d = J0(A) (Var(rho_d) = a + b rho_d + c rho_d^2).
    The value of a candidate is h_eff T_d^2 E_turn[Var] evaluated on the posterior after the candidate's
    information; h_eff = 1 inside a dropout."""
    name = "refaware"

    def __init__(self, mu=30.0, h0=0.05, T_d=2.0, H=2.0, w_e=1.0, sigma_e=0.085,
                 A_grid=None, f_grid=(0.25, 0.5, 1.0), dv_grid=(0.0, 0.15, 0.3), dt=0.01):
        self.mu, self.h0, self.T_d, self.H, self.w_e, self.sigma_e, self.dt = mu, h0, T_d, H, w_e, sigma_e, dt
        A_grid = np.radians([0, 15, 30, 45, 60, 75, 90, 120]) if A_grid is None else np.asarray(A_grid, float)
        AA, FF, DD = np.meshgrid(A_grid, 2 * np.pi * np.asarray(f_grid), np.asarray(dv_grid), indexing="ij")
        self.A, self.om, self.dv = AA.ravel(), FF.ravel(), DD.ravel()
        self.rho = np.abs(j0(self.A))
        self.Jd = j0(self.A)
        self.C = len(self.A)
        T = np.zeros((8, 14))
        T[0:2, 2:4] = np.eye(2); T[0:2, 4:6] = np.eye(2); T[2:4, 8:10] = np.eye(2); T[4:6, 6:8] = np.eye(2); T[6:8, 12:14] = np.eye(2)
        self.T = T
        self._abc = TwoRoleRule._abc.__get__(self)

    def __call__(self, env):
        est, N = env.sim.est, env.N
        w = env.weights
        k = np.maximum(np.abs(est.k).mean(axis=1), 0.05)
        valid = env.last_out["flow_valid"]
        P_vv = 0.5 * (est.P[:, 0, 0] + est.P[:, 1, 1])
        sig_ref2 = np.where(valid, env.sigma_f0 ** 2, P_vv + (0.5 * self.sigma_e * self.H) ** 2)
        sig_eff2 = env.sim.sp.acc_noise ** 2 + k ** 2 * sig_ref2
        P8 = np.einsum("ij,njk,lk->nil", self.T, est.P[:, :14, :14], self.T)
        course = env.last_out["course"]
        Rc = _rot(course)
        v_air_b = np.einsum("nji,nj->ni", Rc, est.v - est.w)
        theta = env.next_turn_angle()
        d_turn = env.sim.ref.dist_to_next_turn()
        p_turn = np.clip(1.0 - d_turn / (env.speed * (self.H + self.T_d)), 0.0, 1.0)
        h = env.hazard(env.last_out["squal"])
        h_eff = np.where(valid, self.h0 + (1.0 - self.h0) * h, 1.0)
        n = self.H / self.dt
        I = np.zeros((N, self.C, 8, 8))
        I[:, :, 0, 0] = (k ** 2 * n / sig_eff2)[:, None]; I[:, :, 1, 1] = (k ** 2 * n / sig_eff2)[:, None]
        I[:, :, 2, 2] = (n / sig_eff2)[:, None]; I[:, :, 3, 3] = (n / sig_eff2)[:, None]
        cross = (k * n / sig_eff2)[:, None, None, None] * self.rho[None, :, None, None] * Rc[:, None, :, :]
        I[:, :, 0:2, 2:4] = cross
        I[:, :, 2:4, 0:2] = np.swapaxes(cross, 2, 3)
        I[:, :, 5, 5] = 0.5 * self.dv[None, :] ** 2 * n / sig_eff2[:, None]
        Pinv = np.linalg.inv(P8 + 1e-12 * np.eye(8))
        Pp = np.linalg.inv(Pinv[:, None] + I)
        a0, b0, c0 = self._abc(Pp, course, k, v_air_b)
        a1, b1, c1 = self._abc(Pp, course + theta, k, v_air_b)
        rd = np.where(valid[:, None], 1.0, self.Jd[None, :])          # exposure only while dead-reckoning
        var = (1 - p_turn)[:, None] * (a0 + b0 * rd + c0 * rd ** 2) + p_turn[:, None] * (a1 + b1 * rd + c1 * rd ** 2)
        cf = np.where(valid, w["c_f"], 0.0)[:, None]
        price = w["c_h"] * 0.5 * self.A[None, :] ** 2 + cf * 0.5 * (self.A * self.om / env.om_c)[None, :] ** 2 + w["c_e"] * self.dv[None, :] ** 2
        feas = (self.A <= env.yaw_acc_cap / self.om ** 2) & (self.A * self.om <= env.yaw_rate_cap) & \
               (self.om >= env.om_min - 1e-9) & (self.om <= env.om_max + 1e-9)
        J = np.where(feas[None, :], price + self.mu * (h_eff * self.T_d ** 2)[:, None] * var, np.inf)
        best = np.argmin(J, axis=1)
        return self.A[best], self.om[best], self.dv[best]


class TwoRoleRule:
    """Superseded: values the in-dropout dither through the algebraic drag channel (onset covariance and mean
    heading). Experiment exp9 showed that model does not predict drift (R^2 0.03); the in-dropout benefit is
    carouselling in the inertial channel, priced by CarouselTwoRoleRule below."""
    name = "tworole"

    def __init__(self, mu=30.0, h0=0.05, T_d=2.0, H=2.0, w_e=1.0, carousel_price=1.0,
                 A_grid=None, f_grid=(0.25, 0.5, 1.0), dv_grid=(0.0, 0.15, 0.3), Ad_grid=None, dt=0.01):
        self.mu, self.h0, self.T_d, self.H, self.w_e, self.cp, self.dt = mu, h0, T_d, H, w_e, carousel_price, dt
        A_grid = np.radians([0, 15, 30, 45, 60, 75, 90, 120]) if A_grid is None else np.asarray(A_grid, float)
        AA, FF, DD = np.meshgrid(A_grid, 2 * np.pi * np.asarray(f_grid), np.asarray(dv_grid), indexing="ij")
        self.A, self.om, self.dv = AA.ravel(), FF.ravel(), DD.ravel()
        self.rho = np.abs(j0(self.A))
        self.C = len(self.A)
        self.Ad = np.radians([0, 15, 30, 45, 60, 75, 90, 105, 120, 135]) if Ad_grid is None else np.asarray(Ad_grid, float)
        self.Jd = j0(self.Ad)                                     # carouselling factor (whole periods)
        # (w, b, k, e) reduction from the 14-state filter
        T = np.zeros((8, 14))
        T[0:2, 2:4] = np.eye(2); T[0:2, 4:6] = np.eye(2)          # w = wm + g
        T[2:4, 8:10] = np.eye(2)                                  # b
        T[4:6, 6:8] = np.eye(2)                                   # k
        T[6:8, 12:14] = np.eye(2)                                 # e
        self.T = T

    # ---------------------------------------------------------------- variance quadratic
    def _abc(self, P, psi, k, v_air_b):
        """P (..., 8, 8); psi, k (N,); v_air_b (N, 2). Returns a, b, c of Var(rho_d) with matching leading dims."""
        N = psi.shape[0]
        R = _rot(psi)                                             # (N, 2, 2)
        U0 = np.zeros((N, 2, 8)); U0[:, :, 0:2] = np.eye(2)
        U1 = np.zeros((N, 2, 8))
        U1[:, :, 2:4] = R / k[:, None, None]
        U1[:, :, 4:6] = -R * v_air_b[:, None, :] / k[:, None, None]
        U1[:, :, 6:8] = self.w_e * R / k[:, None, None]
        extra = P.ndim - 3                                        # candidate dimension(s) between N and the matrix
        shp = (N,) + (1,) * extra + (2, 8)
        U0, U1 = U0.reshape(shp), U1.reshape(shp)
        a = 0.5 * np.einsum("...ai,...ij,...aj->...", U0, P, U0)
        b = np.einsum("...ai,...ij,...aj->...", U0, P, U1)
        c = 0.5 * np.einsum("...ai,...ij,...aj->...", U1, P, U1)
        return a, b, c

    def _carousel_cost(self, a, b, c, w):
        """min over A_d of c_h A_d^2/2 * carousel_price + mu T_d^2 (a + b J + c J^2); returns (cost, index)."""
        J = self.Jd
        price = self.cp * w["c_h"] * 0.5 * self.Ad ** 2
        tot = price + self.mu * self.T_d ** 2 * (a[..., None] + b[..., None] * J + c[..., None] * J ** 2)
        i = np.argmin(tot, axis=-1)
        return np.take_along_axis(tot, i[..., None], axis=-1)[..., 0], i

    @staticmethod
    def _feasible_omega(A, env):
        A = np.maximum(A, 1e-6)
        om = np.minimum(np.minimum(2 * np.pi * 0.5, env.yaw_rate_cap / A), np.sqrt(env.yaw_acc_cap / A))
        return np.clip(om, env.om_min, env.om_max)

    def __call__(self, env):
        est, N = env.sim.est, env.N
        w = env.weights
        k = np.maximum(np.abs(est.k).mean(axis=1), 0.05)
        sig_eff2 = env.sim.sp.acc_noise ** 2 + k ** 2 * env.sigma_f0 ** 2
        P8 = np.einsum("ij,njk,lk->nil", self.T, est.P[:, :14, :14], self.T)
        course = env.last_out["course"]
        Rc = _rot(course)
        v_air_b = np.einsum("nji,nj->ni", Rc, est.v - est.w)
        theta = env.next_turn_angle()
        d_turn = env.sim.ref.dist_to_next_turn()
        p_turn = np.clip(1.0 - d_turn / (env.speed * (self.H + self.T_d)), 0.0, 1.0)
        h = env.hazard(env.last_out["squal"])
        h_eff = self.h0 + (1.0 - self.h0) * h
        valid = env.last_out["flow_valid"]

        # ------------------------------------------------ in a dropout: carouselling amplitude only
        a0, b0, c0 = self._abc(P8, course, k, v_air_b)
        a1, b1, c1 = self._abc(P8, course + theta, k, v_air_b)
        J0i = self.Jd[None, :]
        price_d = self.cp * w["c_h"] * 0.5 * self.Ad ** 2
        var_d = (1 - p_turn)[:, None] * (a0[:, None] + b0[:, None] * J0i + c0[:, None] * J0i ** 2) + \
                p_turn[:, None] * (a1[:, None] + b1[:, None] * J0i + c1[:, None] * J0i ** 2)
        i_d = np.argmin(price_d[None, :] + self.mu * self.T_d ** 2 * var_d, axis=1)
        A_drop = self.Ad[i_d]

        # ------------------------------------------------ flow valid: information probe, valued with best later carouselling
        n = self.H / self.dt
        I = np.zeros((N, self.C, 8, 8))
        kk = (k ** 2 * n / sig_eff2)[:, None]
        I[:, :, 0, 0] = kk; I[:, :, 1, 1] = kk
        I[:, :, 2, 2] = (n / sig_eff2)[:, None]; I[:, :, 3, 3] = (n / sig_eff2)[:, None]
        cross = (k * n / sig_eff2)[:, None, None, None] * self.rho[None, :, None, None] * Rc[:, None, :, :]
        I[:, :, 0:2, 2:4] = cross
        I[:, :, 2:4, 0:2] = np.swapaxes(cross, 2, 3)
        I[:, :, 5, 5] = 0.5 * self.dv[None, :] ** 2 * n / sig_eff2[:, None]
        Pinv = np.linalg.inv(P8 + 1e-12 * np.eye(8))
        Pp = np.linalg.inv(Pinv[:, None] + I)                       # (N, C, 8, 8)
        a0, b0, c0 = self._abc(Pp, course, k, v_air_b)
        a1, b1, c1 = self._abc(Pp, course + theta, k, v_air_b)
        C0, _ = self._carousel_cost(a0, b0, c0, w)
        C1, _ = self._carousel_cost(a1, b1, c1, w)
        value = h_eff[:, None] * ((1 - p_turn)[:, None] * C0 + p_turn[:, None] * C1)
        price = (w["c_h"] * 0.5 * self.A ** 2 + w["c_f"] * 0.5 * (self.A * self.om / env.om_c) ** 2 + w["c_e"] * self.dv ** 2)
        feas = (self.A <= env.yaw_acc_cap / self.om ** 2) & (self.A * self.om <= env.yaw_rate_cap) & \
               (self.om >= env.om_min - 1e-9) & (self.om <= env.om_max + 1e-9)
        Jc = np.where(feas[None, :], price[None, :] + value, np.inf)
        best = np.argmin(Jc, axis=1)
        A_pre, om_pre, dv_pre = self.A[best], self.om[best], self.dv[best]

        A = np.where(valid, A_pre, A_drop)
        om = np.where(valid, om_pre, self._feasible_omega(A_drop, env))
        dv = np.where(valid, dv_pre, 0.0)
        return A, om, dv


class CarouselTwoRoleRule:
    """Two-role probing, each role valued with the model the mechanism experiments validated (exp9, exp9b).

    Information role (flow valid): a candidate probe (A, omega, dv) yields the posterior Pp of (w, b, k, e)
    (information rate with the optic-flow reference). Its value is the hazard-weighted cost of the next dropout,
        h_eff [ T_d^2 E_turn Var_alg(Pp)  +  min_Ad ( c_h A_d^2 / (2 mu) + V_car(Pp, A_d) ) ],
    where Var_alg is the full-covariance algebraic drift variance (wind-bias cancellation, turn-aware) and the
    second term is the best carouselling the vehicle can do once the dropout starts.

    Carouselling role (flow invalid): body-fixed specific-force errors beta = db + de are integrated by the
    inertial channel in the world frame, R(psi(t)) beta, so a dither of amplitude A_d scales the integrated
    error by its mean resultant J0(A_d). With sigma_beta^2 the filter's per-axis variance of beta,
        V_car(A_d) = (T_c^2 / 2)^2 sigma_beta^2 J0(A_d)^2,
    the measured law E|dp|^2 = c0 + c1 rho_d^2 (R^2 0.89-1.00). The rule picks
        A_d = argmin  c_h A_d^2 / 2 + mu V_car(A_d).
    Parameters: mu (exchange rate), h0 (hazard floor), T_d (algebraic horizon), T_c (carouselling horizon)."""
    name = "tworole_c"

    def __init__(self, mu=30.0, h0=0.05, T_d=2.0, T_c=3.0, H=2.0, w_e=1.0,
                 A_grid=None, f_grid=(0.25, 0.5, 1.0), dv_grid=(0.0, 0.15, 0.3), Ad_grid=None, dt=0.01):
        self.mu, self.h0, self.T_d, self.T_c, self.H, self.w_e, self.dt = mu, h0, T_d, T_c, H, w_e, dt
        A_grid = np.radians([0, 15, 30, 45, 60, 75, 90, 120]) if A_grid is None else np.asarray(A_grid, float)
        AA, FF, DD = np.meshgrid(A_grid, 2 * np.pi * np.asarray(f_grid), np.asarray(dv_grid), indexing="ij")
        self.A, self.om, self.dv = AA.ravel(), FF.ravel(), DD.ravel()
        self.rho = np.abs(j0(self.A))
        self.C = len(self.A)
        self.Ad = np.radians([0, 15, 30, 45, 60, 75, 90, 105, 120, 135]) if Ad_grid is None else np.asarray(Ad_grid, float)
        self.J2 = j0(self.Ad) ** 2
        T = np.zeros((8, 14))
        T[0:2, 2:4] = np.eye(2); T[0:2, 4:6] = np.eye(2); T[2:4, 8:10] = np.eye(2); T[4:6, 6:8] = np.eye(2); T[6:8, 12:14] = np.eye(2)
        self.T = T
        self._abc = TwoRoleRule._abc.__get__(self)

    @staticmethod
    def sigma_beta2(P8):
        """Per-axis variance of the body-fixed specific-force error b + e from the (w, b, k, e) covariance."""
        Pbb = P8[..., 2:4, 2:4]; Pee = P8[..., 6:8, 6:8]; Pbe = P8[..., 2:4, 6:8]
        return 0.5 * (np.trace(Pbb, axis1=-2, axis2=-1) + np.trace(Pee, axis1=-2, axis2=-1) + 2 * np.trace(Pbe, axis1=-2, axis2=-1))

    def carousel_cost(self, s2, c_h):
        """min over A_d of c_h A_d^2/2 + mu V_car(A_d); s2 has any shape. Returns (cost, index)."""
        tot = c_h * 0.5 * self.Ad ** 2 + self.mu * (0.5 * self.T_c ** 2) ** 2 * s2[..., None] * self.J2
        i = np.argmin(tot, axis=-1)
        return np.take_along_axis(tot, i[..., None], axis=-1)[..., 0], i

    def __call__(self, env):
        est, N = env.sim.est, env.N
        w = env.weights
        k = np.maximum(np.abs(est.k).mean(axis=1), 0.05)
        valid = env.last_out["flow_valid"]
        sig_eff2 = env.sim.sp.acc_noise ** 2 + k ** 2 * env.sigma_f0 ** 2
        P8 = np.einsum("ij,njk,lk->nil", self.T, est.P[:, :14, :14], self.T)
        course = env.last_out["course"]
        Rc = _rot(course)
        v_air_b = np.einsum("nji,nj->ni", Rc, est.v - est.w)
        theta = env.next_turn_angle()
        d_turn = env.sim.ref.dist_to_next_turn()
        p_turn = np.clip(1.0 - d_turn / (env.speed * (self.H + self.T_d)), 0.0, 1.0)
        h = env.hazard(env.last_out["squal"])
        h_eff = self.h0 + (1.0 - self.h0) * h

        # ------------------------------------------------ dropout: carouselling amplitude
        _, i_d = self.carousel_cost(self.sigma_beta2(P8), w["c_h"])
        A_drop = self.Ad[i_d]

        # ------------------------------------------------ flow valid: information probe
        n = self.H / self.dt
        I = np.zeros((N, self.C, 8, 8))
        kk = (k ** 2 * n / sig_eff2)[:, None]
        I[:, :, 0, 0] = kk; I[:, :, 1, 1] = kk
        I[:, :, 2, 2] = (n / sig_eff2)[:, None]; I[:, :, 3, 3] = (n / sig_eff2)[:, None]
        cross = (k * n / sig_eff2)[:, None, None, None] * self.rho[None, :, None, None] * Rc[:, None, :, :]
        I[:, :, 0:2, 2:4] = cross
        I[:, :, 2:4, 0:2] = np.swapaxes(cross, 2, 3)
        I[:, :, 5, 5] = 0.5 * self.dv[None, :] ** 2 * n / sig_eff2[:, None]
        Pinv = np.linalg.inv(P8 + 1e-12 * np.eye(8))
        Pp = np.linalg.inv(Pinv[:, None] + I)                       # (N, C, 8, 8)
        a0, b0, c0 = self._abc(Pp, course, k, v_air_b)
        a1, b1, c1 = self._abc(Pp, course + theta, k, v_air_b)
        var_alg = (1 - p_turn)[:, None] * (a0 + b0 + c0) + p_turn[:, None] * (a1 + b1 + c1)
        car, _ = self.carousel_cost(self.sigma_beta2(Pp), w["c_h"])
        value = h_eff[:, None] * (self.mu * self.T_d ** 2 * var_alg + car)
        price = w["c_h"] * 0.5 * self.A ** 2 + w["c_f"] * 0.5 * (self.A * self.om / env.om_c) ** 2 + w["c_e"] * self.dv ** 2
        feas = (self.A <= env.yaw_acc_cap / self.om ** 2) & (self.A * self.om <= env.yaw_rate_cap) &                (self.om >= env.om_min - 1e-9) & (self.om <= env.om_max + 1e-9)
        Jc = np.where(feas[None, :], price[None, :] + value, np.inf)
        best = np.argmin(Jc, axis=1)
        A_pre, om_pre, dv_pre = self.A[best], self.om[best], self.dv[best]
        A = np.where(valid, A_pre, A_drop)
        om = np.where(valid, om_pre, TwoRoleRule._feasible_omega(A_drop, env))
        dv = np.where(valid, dv_pre, 0.0)
        return A, om, dv
