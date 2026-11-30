"""Cascaded position -> geometric attitude controller (Lee et al. 2010) with
optional drag feed-forward from the estimated drag coefficient and wind.

Also hosts the probe signal generator: a heading dither
psi_ref = course + A sin(phi), phi' = omega, and a lateral excursion added to
the position reference, d(t) = -(dv/omega2) cos(phi2) n_hat, so that the
velocity excursion is dv sin(phi2) n_hat perpendicular to the course.
"""
import numpy as np
from .mathutil import vee, rot_from_z_yaw, mT, mTv, mv, wrap_angle


class Controller:
    def __init__(self, N, vp, cp, mass=None):
        self.N = N
        self.vp = vp
        self.cp = cp
        self.m = np.full(N, vp.mass) if mass is None else np.asarray(mass, dtype=float).copy()
        self.J = np.asarray(vp.J, dtype=float)
        self.K_R = np.asarray(cp.K_R, dtype=float)
        self.K_w = np.asarray(cp.K_w, dtype=float)
        self.psi_ref_prev = None

    def compute(self, p_hat, v_hat, R_hat, om, p_ref, v_ref, a_ref, psi_ref, psi_rate_ref,
                k_hat=None, w_hat=None, tilt_max=None):
        cp, vp = self.cp, self.vp
        tilt_max = cp.tilt_max if tilt_max is None else tilt_max
        e_p = p_ref - p_hat
        e_v = v_ref - v_hat
        a_cmd = np.empty((self.N, 3))
        a_cmd[:, :2] = cp.kp_pos * e_p[:, :2] + cp.kd_pos * e_v[:, :2] + a_ref[:, :2]
        a_cmd[:, 2] = cp.kp_z * e_p[:, 2] + cp.kd_z * e_v[:, 2] + a_ref[:, 2] + vp.g
        if cp.drag_ff and k_hat is not None:
            w3 = np.zeros((self.N, 3))
            w3[:, :2] = w_hat
            v_air_b = mTv(R_hat, v_hat - w3)
            k3 = np.zeros((self.N, 3))
            k3[:, :2] = k_hat
            a_cmd += mv(R_hat, k3 * v_air_b)            # cancel the estimated drag deceleration
        # tilt limit
        ah = np.linalg.norm(a_cmd[:, :2], axis=1)
        amax = np.maximum(a_cmd[:, 2], 1.0) * np.tan(np.asarray(tilt_max))
        scale = np.minimum(1.0, amax / np.maximum(ah, 1e-9))
        a_cmd[:, :2] *= scale[:, None]
        f = self.m[:, None] * a_cmd
        fn = np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-9)
        b3 = f / fn
        T = np.sum(f * R_hat[:, :, 2], axis=1)
        R_d = rot_from_z_yaw(b3, psi_ref)
        e_R = 0.5 * vee(np.matmul(mT(R_d), R_hat) - np.matmul(mT(R_hat), R_d))
        om_d_w = np.zeros((self.N, 3))
        om_d_w[:, 2] = psi_rate_ref
        om_d_b = mTv(R_hat, om_d_w)
        e_w = om - om_d_b
        tau = -self.K_R[None, :] * e_R - self.K_w[None, :] * e_w + np.cross(om, self.J[None, :] * om)
        return T, tau


class ProbeSignal:
    """Generates the dither and lateral-excursion references with slew limits."""

    def __init__(self, N, dt, omega2=2 * np.pi * 0.5, A_slew=2.0, dv_slew=1.0, om_slew=10.0):
        self.N = N
        self.dt = dt
        self.A = np.zeros(N)
        self.omega = np.full(N, 2 * np.pi * 0.5)
        self.dv = np.zeros(N)
        self.A_cmd = np.zeros(N)
        self.omega_cmd = self.omega.copy()
        self.dv_cmd = np.zeros(N)
        self.phi = np.zeros(N)
        self.phi2 = np.zeros(N)
        self.omega2 = omega2
        self.A_slew = A_slew
        self.dv_slew = dv_slew
        self.om_slew = om_slew

    def reset(self):
        self.A[:] = 0.0
        self.dv[:] = 0.0
        self.A_cmd[:] = 0.0
        self.dv_cmd[:] = 0.0
        self.phi[:] = 0.0
        self.phi2[:] = 0.0

    def command(self, A=None, omega=None, dv=None):
        if A is not None:
            self.A_cmd = np.asarray(A, dtype=float).copy()
        if omega is not None:
            self.omega_cmd = np.asarray(omega, dtype=float).copy()
        if dv is not None:
            self.dv_cmd = np.asarray(dv, dtype=float).copy()

    def step(self, course, course_rate, n_hat):
        dt = self.dt
        self.A += np.clip(self.A_cmd - self.A, -self.A_slew * dt, self.A_slew * dt)
        self.omega += np.clip(self.omega_cmd - self.omega, -self.om_slew * dt, self.om_slew * dt)
        self.dv += np.clip(self.dv_cmd - self.dv, -self.dv_slew * dt, self.dv_slew * dt)
        self.phi = self.phi + self.omega * dt
        self.phi2 = self.phi2 + self.omega2 * dt
        psi_ref = course + self.A * np.sin(self.phi)
        psi_rate_ref = course_rate + self.A * self.omega * np.cos(self.phi)
        amp = self.dv / self.omega2
        d = (-amp * np.cos(self.phi2))[:, None] * n_hat
        dd = (self.dv * np.sin(self.phi2))[:, None] * n_hat
        ddd = (self.dv * self.omega2 * np.cos(self.phi2))[:, None] * n_hat
        return psi_ref, psi_rate_ref, d, dd, ddd
