"""Vectorised unscented Kalman filter for wind, drag, bias, lever arm and the
slow attitude error.

State x = [v (2), wm (2), g (2), k (2), b (2), r (2), e (2)]  (14 states)
  v  : horizontal ground velocity in the odometry (world) frame
  wm : slow mean wind in the odometry frame (random walk, small diffusion)
  g  : zero-mean gust, first-order Gauss-Markov (tau_f, sigma_gf)
  k  : rotor drag over mass per body axis, slow random walk (battery, payload)
  b  : horizontal accelerometer bias (incl. thrust misalignment), random walk
  r  : optic-flow sensor lever arm from the yaw axis, near-constant
  e  : slowly varying error of the IMU-only attitude estimate, expressed as the
       equivalent body-frame horizontal specific-force error (m/s^2),
       first-order Gauss-Markov (tau_e, sigma_e). It enters the velocity
       process through the thrust direction but NOT the accelerometer, which
       is what makes it separable from b while optic flow is available and
       lets the filter extrapolate it through a dropout.
Wind seen by the drag model: w = wm + g.

Process (horizontal world acceleration with the IMU-only attitude R_hat):
  a = f_T tz_hat + B (b + e - k (.) v_air_b),   v_air_b = B^T (v - w)
because the complementary filter absorbs the accelerometer bias into its tilt
estimate (R_hat = R exp(eps^), eps = (b_y, -b_x, 0)/g).
Measurements: acc_xy = -k (.) v_air_b + b ; flow = B^T v + om_z x r (when valid).
Position is integrated from v_hat outside the filter (odometry). PosWindUKF below carries it as two further
states instead, so that reacquisition of the flow corrects the drift a dropout left.

Why the mean/gust split: a single zero-mean Gauss-Markov wind state shrinks a
non-zero mean wind toward zero; a single random-walk wind state lets the
magnitude wander along the k-|w| direction that a heading dither alone cannot
resolve. Splitting the slow mean from the gusts keeps both behaviours right.
"""
import numpy as np

IV, IWM, IG, IK, IB, IR, IE = (slice(0, 2), slice(2, 4), slice(4, 6), slice(6, 8), slice(8, 10), slice(10, 12),
                               slice(12, 14))


class WindUKF:
    n = 14

    def __init__(self, N, dt, sigma_a, tau_f=4.0, sigma_gf=0.3, k0=0.3, wm_rw=0.02,
                 sig_v0=0.3, sig_w0=2.0, sig_g0=0.3, sig_k0=0.03, sig_b0=0.2, sig_r0=0.01,
                 tau_e=5.0, sigma_e=0.085,
                 q_acc=0.1, k_rw=2e-3, b_rw=2e-3, r_rw=1e-5, alpha=0.5, beta=2.0, kappa=0.0,
                 flow_sigma_inflate=1.2):
        self.N, self.dt, self.sigma_a = N, dt, sigma_a
        n = self.n
        self.lam = alpha ** 2 * (n + kappa) - n
        self.gamma = np.sqrt(n + self.lam)
        self.Wm = np.full(2 * n + 1, 1.0 / (2 * (n + self.lam)))
        self.Wc = self.Wm.copy()
        self.Wm[0] = self.lam / (n + self.lam)
        self.Wc[0] = self.lam / (n + self.lam) + (1 - alpha ** 2 + beta)
        self.a_g = np.exp(-dt / tau_f)
        self.a_e = np.exp(-dt / tau_e)
        q_g = sigma_gf ** 2 * (1 - self.a_g ** 2)
        q_e = sigma_e ** 2 * (1 - self.a_e ** 2)
        self.q = np.array([(q_acc * dt) ** 2] * 2 + [wm_rw ** 2 * dt] * 2 + [q_g] * 2 +
                          [(k_rw ** 2) * dt] * 2 + [(b_rw ** 2) * dt] * 2 + [(r_rw ** 2) * dt] * 2 + [q_e] * 2)
        self.P0 = np.diag([sig_v0 ** 2] * 2 + [sig_w0 ** 2] * 2 + [sig_g0 ** 2] * 2 + [sig_k0 ** 2] * 2 +
                          [sig_b0 ** 2] * 2 + [sig_r0 ** 2] * 2 + [sigma_e ** 2] * 2)
        self.k0 = k0
        self.flow_inflate = flow_sigma_inflate
        # drag coefficient used by the (drag-aware) attitude filter, per env (N, 2); None if the attitude
        # filter is drag-unaware of the residual, i.e. absorbs only the accelerometer bias
        self.k_att = None
        self.reset()

    def reset(self, v0=None, p0=None, k0=None, r0=None):
        N = self.N
        self.x = np.zeros((N, self.n))
        if v0 is not None:
            self.x[:, IV] = v0
        self.x[:, IK] = self.k0 if k0 is None else k0
        if r0 is not None:
            self.x[:, IR] = r0
        self.P = np.tile(self.P0, (N, 1, 1))
        self.p_hat = np.zeros((N, 2)) if p0 is None else np.asarray(p0, float).copy()
        self._X = self._sigma_points()

    # ------------------------------------------------------------------ helpers
    def _sigma_points(self):
        P = 0.5 * (self.P + np.swapaxes(self.P, 1, 2)) + 1e-12 * np.eye(self.n)[None]
        try:
            L = np.linalg.cholesky(P)
        except np.linalg.LinAlgError:
            P = P + 1e-8 * np.eye(self.n)[None]
            L = np.linalg.cholesky(P)
        X = np.empty((self.N, 2 * self.n + 1, self.n))
        X[:, 0] = self.x
        X[:, 1:self.n + 1] = self.x[:, None, :] + self.gamma * np.swapaxes(L, 1, 2)
        X[:, self.n + 1:] = self.x[:, None, :] - self.gamma * np.swapaxes(L, 1, 2)
        return X

    @staticmethod
    def _BT(B, u):
        return np.einsum("nji,nsj->nsi", B, u)

    @staticmethod
    def _B(B, u):
        return np.einsum("nij,nsj->nsi", B, u)

    # ------------------------------------------------------------------ predict
    def predict(self, R_hat, f_T):
        dt = self.dt
        B = R_hat[:, :2, :2]
        tz = R_hat[:, :2, 2]
        X = self._sigma_points()
        v, wm, g, k, b, e = X[..., IV], X[..., IWM], X[..., IG], X[..., IK], X[..., IB], X[..., IE]
        v_air_b = self._BT(B, v - wm - g)
        # If the attitude filter is drag-aware with coefficient k_att, it absorbs the residual
        # drag (k - k_att) v_air into its tilt as well, so the kinematic channel sees (2k - k_att) v_air.
        k_kin = k if self.k_att is None else (2.0 * k - self.k_att[:, None, :])
        a_xy = f_T[:, None, None] * tz[:, None, :] + self._B(B, b + e - k_kin * v_air_b)
        Xp = X.copy()
        Xp[..., IV] = v + dt * a_xy
        Xp[..., IG] = self.a_g * g
        Xp[..., IE] = self.a_e * e
        xm = np.einsum("s,nsi->ni", self.Wm, Xp)
        d = Xp - xm[:, None, :]
        P = np.einsum("s,nsi,nsj->nij", self.Wc, d, d) + np.diag(self.q)[None]
        self.x, self.P = xm, P
        self._X = Xp

    # ------------------------------------------------------------------ update
    def _update(self, Z, z, Rm, mask=None):
        X = self._X
        zm = np.einsum("s,nsi->ni", self.Wm, Z)
        dz = Z - zm[:, None, :]
        dx = X - self.x[:, None, :]
        S = np.einsum("s,nsi,nsj->nij", self.Wc, dz, dz) + Rm
        C = np.einsum("s,nsi,nsj->nij", self.Wc, dx, dz)
        K = np.swapaxes(np.linalg.solve(np.swapaxes(S, 1, 2), np.swapaxes(C, 1, 2)), 1, 2)
        innov = z - zm
        x_new = self.x + np.einsum("nij,nj->ni", K, innov)
        P_new = self.P - np.einsum("nij,njk,nlk->nil", K, S, K)
        nis = np.einsum("ni,ni->n", innov, np.linalg.solve(S, innov[..., None])[..., 0])
        if mask is not None:
            m = mask[:, None]
            x_new = np.where(m, x_new, self.x)
            P_new = np.where(m[:, :, None], P_new, self.P)
            nis = np.where(mask, nis, np.nan)
        self.x, self.P = x_new, 0.5 * (P_new + np.swapaxes(P_new, 1, 2))
        self._X = self._sigma_points()
        return nis

    def update_acc(self, acc_xy, R_hat, mask=None):
        B = R_hat[:, :2, :2]
        X = self._X
        v, wm, g, k, b = X[..., IV], X[..., IWM], X[..., IG], X[..., IK], X[..., IB]
        Z = -k * self._BT(B, v - wm - g) + b
        Rm = np.tile(np.eye(2) * self.sigma_a ** 2, (self.N, 1, 1))
        return self._update(Z, acc_xy, Rm, mask)

    def update_flow(self, flow, om_z, flow_sigma, R_hat, valid):
        B = R_hat[:, :2, :2]
        X = self._X
        v, r = X[..., IV], X[..., IR]
        Z = self._BT(B, v) + np.stack([-om_z[:, None] * r[..., 1], om_z[:, None] * r[..., 0]], axis=-1)
        s2 = (self.flow_inflate * flow_sigma) ** 2
        Rm = np.zeros((self.N, 2, 2))
        Rm[:, 0, 0] = s2
        Rm[:, 1, 1] = s2
        return self._update(Z, flow, Rm, valid)

    def step(self, meas):
        R_hat = meas["R_hat"]
        f_T = meas["acc"][:, 2]
        self.predict(R_hat, f_T)
        nis_a = self.update_acc(meas["acc"][:, :2], R_hat)
        nis_f = self.update_flow(meas["flow"], meas["gyro"][:, 2], meas["flow_sigma"], R_hat, meas["flow_valid"])
        self.p_hat = self.p_hat + self.dt * self.x[:, IV]
        return nis_a, nis_f

    # ------------------------------------------------------------------ accessors
    @property
    def v(self):
        return self.x[:, IV]

    @property
    def w(self):
        return self.x[:, IWM] + self.x[:, IG]

    @property
    def wm(self):
        return self.x[:, IWM]

    @property
    def k(self):
        return self.x[:, IK]

    @property
    def b(self):
        return self.x[:, IB]

    @property
    def r(self):
        return self.x[:, IR]

    @property
    def e(self):
        return self.x[:, IE]

    def Pw(self):
        """Per-axis-averaged variance of the total wind w = wm + g."""
        P = self.P
        return 0.5 * (P[:, 2, 2] + P[:, 3, 3] + P[:, 4, 4] + P[:, 5, 5] + 2 * (P[:, 2, 4] + P[:, 3, 5]))

    def Pwm(self):
        return 0.5 * (self.P[:, 2, 2] + self.P[:, 3, 3])

    def Pb(self):
        return 0.5 * (self.P[:, 8, 8] + self.P[:, 9, 9])

    def Pk(self):
        return 0.5 * (self.P[:, 6, 6] + self.P[:, 7, 7])

    def Pe(self):
        return 0.5 * (self.P[:, 12, 12] + self.P[:, 13, 13])

    def dead_reckoning_velocity_var(self):
        """Predicted per-axis variance of the drag-model velocity during a
        dropout, v = w - (a - b)/k: wind variance + bias variance / k^2 +
        airspeed^2 * k variance / k^2 (first order)."""
        k = np.maximum(np.abs(self.k), 0.05)
        kk = 0.5 * (k[:, 0] ** 2 + k[:, 1] ** 2)
        v_air = np.linalg.norm(self.v - self.w, axis=1)
        return self.Pw() + self.Pb() / kk + (v_air ** 2) * self.Pk() / kk

    def nees(self, v_true, w_true, k_true, b_true, r_true, e_true=None):
        """NEES on the 10-dimensional reduction (v, w = wm + g, k, b, r); with
        e_true given, on the 12-dimensional reduction including e."""
        m = 12 if e_true is not None else 10
        T = np.zeros((m, 14))
        T[0:2, 0:2] = np.eye(2)
        T[2:4, 2:4] = np.eye(2)
        T[2:4, 4:6] = np.eye(2)
        T[4:10, 6:12] = np.eye(6)
        if e_true is not None:
            T[10:12, 12:14] = np.eye(2)
        xr = self.x @ T.T
        Pr = np.einsum("ij,njk,lk->nil", T, self.P, T)
        parts = [v_true, w_true, k_true, b_true, r_true] + ([e_true] if e_true is not None else [])
        e = xr - np.concatenate(parts, axis=1)
        return np.einsum("ni,ni->n", e, np.linalg.solve(Pr, e[..., None])[..., 0])


IP = slice(14, 16)


class PosWindUKF(WindUKF):
    """WindUKF with the horizontal position as two further states (p' = v), 16 states in all.

    Position is never measured, but carrying it in the state keeps its cross-covariance with the velocity,
    the bias and the attitude error. During an optic-flow dropout these errors write a signature into the
    velocity; when the flow returns, the velocity innovation reveals it and the update corrects the position
    through that cross-covariance. What no update can recover is the position variance conditioned on the
    velocity, tr(P_pp - P_pv P_vv^-1 P_vp), returned by unrecoverable()."""
    n = 16

    def reset(self, v0=None, p0=None, k0=None, r0=None):
        if self.P0.shape[0] == 14:
            P0 = np.zeros((16, 16))
            P0[:14, :14] = self.P0
            P0[14, 14] = P0[15, 15] = 1e-4
            self.P0 = P0
            self.q = np.concatenate([self.q, [1e-10, 1e-10]])
        super().reset(v0=v0, p0=p0, k0=k0, r0=r0)
        self.x[:, IP] = self.p_hat

    def predict(self, R_hat, f_T):
        dt = self.dt
        B = R_hat[:, :2, :2]
        tz = R_hat[:, :2, 2]
        X = self._sigma_points()
        v, wm, g, k, b, e = X[..., IV], X[..., IWM], X[..., IG], X[..., IK], X[..., IB], X[..., IE]
        v_air_b = self._BT(B, v - wm - g)
        k_kin = k if self.k_att is None else (2.0 * k - self.k_att[:, None, :])
        a_xy = f_T[:, None, None] * tz[:, None, :] + self._B(B, b + e - k_kin * v_air_b)
        Xp = X.copy()
        Xp[..., IV] = v + dt * a_xy
        Xp[..., IP] = X[..., IP] + dt * (v + 0.5 * dt * a_xy)
        Xp[..., IG] = self.a_g * g
        Xp[..., IE] = self.a_e * e
        xm = np.einsum("s,nsi->ni", self.Wm, Xp)
        d = Xp - xm[:, None, :]
        P = np.einsum("s,nsi,nsj->nij", self.Wc, d, d) + np.diag(self.q)[None]
        self.x, self.P = xm, P
        self._X = Xp

    def step(self, meas):
        R_hat = meas["R_hat"]
        f_T = meas["acc"][:, 2]
        self.predict(R_hat, f_T)
        nis_a = self.update_acc(meas["acc"][:, :2], R_hat)
        nis_f = self.update_flow(meas["flow"], meas["gyro"][:, 2], meas["flow_sigma"], R_hat, meas["flow_valid"])
        self.p_hat = self.x[:, IP].copy()
        return nis_a, nis_f

    def unrecoverable(self):
        """tr(P_pp - P_pv P_vv^-1 P_vp): position variance no velocity measurement can remove."""
        P = self.P
        Ppp, Ppv, Pvv = P[:, IP, IP], P[:, IP, IV], P[:, IV, IV]
        X = np.linalg.solve(Pvv, np.swapaxes(Ppv, 1, 2))
        return np.trace(Ppp - Ppv @ X, axis1=1, axis2=2)


class InertialKF:
    """Baseline: no drag model. Velocity is propagated by integrating the
    accelerometer (INS mechanisation with the IMU-only attitude, which already
    absorbs the accelerometer bias) with a slowly varying residual acceleration
    error state (Gauss-Markov); optic flow corrects velocity when valid.
    During dropouts the velocity error grows with the unobserved part of the
    residual error (second-order position drift)."""

    def __init__(self, N, dt, sigma_a, sig_v0=0.3, tau_e=5.0, sigma_e=0.085, q_acc=0.1, flow_sigma_inflate=1.2):
        self.N, self.dt, self.sigma_a = N, dt, sigma_a
        self.a_e = np.exp(-dt / tau_e)
        self.P0 = np.diag([sig_v0 ** 2] * 2 + [sigma_e ** 2] * 2)
        self.q = np.array([(sigma_a * dt) ** 2 + (q_acc * dt) ** 2] * 2 + [sigma_e ** 2 * (1 - self.a_e ** 2)] * 2)
        self.flow_inflate = flow_sigma_inflate
        self.reset()

    def reset(self, v0=None, p0=None, **kw):
        self.x = np.zeros((self.N, 4))
        if v0 is not None:
            self.x[:, :2] = v0
        self.P = np.tile(self.P0, (self.N, 1, 1))
        self.p_hat = np.zeros((self.N, 2)) if p0 is None else np.asarray(p0, float).copy()

    def step(self, meas):
        dt = self.dt
        R = meas["R_hat"]
        acc = meas["acc"]
        v, e = self.x[:, :2], self.x[:, 2:]
        acc_c = acc.copy()
        acc_c[:, :2] += e                                   # process error enters like a body-frame specific force
        a_xy = np.einsum("nij,nj->ni", R[:, :2, :], acc_c)
        F = np.tile(np.eye(4), (self.N, 1, 1))
        F[:, 0:2, 2:4] = dt * R[:, :2, :2]
        F[:, 2, 2] = self.a_e
        F[:, 3, 3] = self.a_e
        self.x = np.concatenate([v + dt * a_xy, self.a_e * e], axis=1)
        self.P = np.einsum("nij,njk,nlk->nil", F, self.P, F) + np.diag(self.q)[None]
        valid = meas["flow_valid"]
        B = R[:, :2, :2]
        H = np.zeros((self.N, 2, 4))
        H[:, :, 0:2] = np.swapaxes(B, 1, 2)
        z = meas["flow"]
        zhat = np.einsum("nji,nj->ni", B, self.x[:, :2])
        s2 = (self.flow_inflate * meas["flow_sigma"]) ** 2
        Rm = np.zeros((self.N, 2, 2))
        Rm[:, 0, 0] = s2
        Rm[:, 1, 1] = s2
        S = np.einsum("nij,njk,nlk->nil", H, self.P, H) + Rm
        PHt = np.einsum("nij,nkj->nik", self.P, H)
        K = np.swapaxes(np.linalg.solve(np.swapaxes(S, 1, 2), np.swapaxes(PHt, 1, 2)), 1, 2)
        x_new = self.x + np.einsum("nij,nj->ni", K, z - zhat)
        P_new = self.P - np.einsum("nij,njk,nlk->nil", K, S, K)
        m = valid[:, None]
        self.x = np.where(m, x_new, self.x)
        self.P = np.where(m[:, :, None], P_new, self.P)
        self.p_hat = self.p_hat + dt * self.x[:, :2]

    @property
    def v(self):
        return self.x[:, :2]
