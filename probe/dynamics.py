"""Vectorised 6-DoF quadrotor rigid body with linear rotor drag and wind.

World frame: x east, y north, z up. Body frame: x forward, y left, z up.
Forces: gravity, collective thrust along body z, rotor drag
F_drag,body = -m * k (.) (R^T (v - w)) with k the per-axis drag-over-mass
coefficient (Martin and Salaun 2010; Faessler et al. 2018). The horizontal
body-frame accelerometer therefore measures -k (.) v_air,body plus bias.
"""
import numpy as np
from .mathutil import quat_to_rot, quat_deriv, quat_normalize, mv, mTv


class RigidBody:
    def __init__(self, N, vp, rng=None, k_drag=None, mass=None):
        self.N = N
        self.vp = vp
        self.g = vp.g
        self.J = np.asarray(vp.J, dtype=float)
        self.m = np.full(N, vp.mass) if mass is None else np.asarray(mass, dtype=float).copy()
        self.k = np.tile(np.asarray(vp.k_drag, dtype=float), (N, 1)) if k_drag is None else np.asarray(k_drag, dtype=float).copy()
        self.p = np.zeros((N, 3))
        self.v = np.zeros((N, 3))
        self.q = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (N, 1))
        self.om = np.zeros((N, 3))
        self.T = self.m * self.g
        self.tau = np.zeros((N, 3))
        self.T_cmd = self.T.copy()
        self.tau_cmd = np.zeros((N, 3))
        self.a = np.zeros((N, 3))           # last true world acceleration
        self.f_b = np.zeros((N, 3))         # last true specific force in body frame
        self.f_b[:, 2] = self.g

    def reset(self, p0, yaw0, v0=None):
        self.p = np.asarray(p0, dtype=float).copy()
        self.v = np.zeros((self.N, 3)) if v0 is None else np.asarray(v0, dtype=float).copy()
        yaw0 = np.asarray(yaw0, dtype=float)
        self.q = np.stack([np.cos(yaw0 / 2), np.zeros_like(yaw0), np.zeros_like(yaw0), np.sin(yaw0 / 2)], axis=1)
        self.om = np.zeros((self.N, 3))
        self.T = self.m * self.g
        self.tau = np.zeros((self.N, 3))
        self.T_cmd = self.T.copy()
        self.tau_cmd = np.zeros((self.N, 3))
        self.a = np.zeros((self.N, 3))
        self.f_b = np.zeros((self.N, 3))
        self.f_b[:, 2] = self.g

    def set_command(self, T_cmd, tau_cmd):
        vp = self.vp
        self.T_cmd = np.clip(T_cmd, vp.thrust_min, vp.thrust_max)
        tau = np.asarray(tau_cmd, dtype=float).copy()
        tau[:, :2] = np.clip(tau[:, :2], -vp.tau_xy_max, vp.tau_xy_max)
        tau[:, 2] = np.clip(tau[:, 2], -vp.tau_z_max, vp.tau_z_max)
        self.tau_cmd = tau

    def forces(self, v, q, T, w):
        """Return (world acceleration, body specific force)."""
        R = quat_to_rot(q)
        v_air_b = mTv(R, v - w)
        f_drag_b = -self.k * v_air_b                      # specific force from drag, body
        f_b = f_drag_b.copy()
        f_b[:, 2] += T / self.m                           # thrust specific force
        a = mv(R, f_b)
        a[:, 2] -= self.g
        return a, f_b

    def deriv(self, p, v, q, om, T, tau, w):
        a, _ = self.forces(v, q, T, w)
        dq = quat_deriv(q, om)
        Jom = self.J[None, :] * om
        dom = (tau - np.cross(om, Jom)) / self.J[None, :]
        return v, a, dq, dom

    def step(self, dt, w, integrator="rk4"):
        """Advance one physics step with wind w (N, 3)."""
        alpha = 1.0 - np.exp(-dt / self.vp.motor_tau)
        self.T = self.T + alpha * (self.T_cmd - self.T)
        self.tau = self.tau + alpha * (self.tau_cmd - self.tau)
        p, v, q, om, T, tau = self.p, self.v, self.q, self.om, self.T, self.tau
        if integrator == "rk4":
            k1 = self.deriv(p, v, q, om, T, tau, w)
            k2 = self.deriv(p + 0.5 * dt * k1[0], v + 0.5 * dt * k1[1], q + 0.5 * dt * k1[2], om + 0.5 * dt * k1[3], T, tau, w)
            k3 = self.deriv(p + 0.5 * dt * k2[0], v + 0.5 * dt * k2[1], q + 0.5 * dt * k2[2], om + 0.5 * dt * k2[3], T, tau, w)
            k4 = self.deriv(p + dt * k3[0], v + dt * k3[1], q + dt * k3[2], om + dt * k3[3], T, tau, w)
            self.p = p + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            self.v = v + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            self.q = quat_normalize(q + dt / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]))
            self.om = om + dt / 6 * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3])
        elif integrator == "heun":
            k1 = self.deriv(p, v, q, om, T, tau, w)
            k2 = self.deriv(p + dt * k1[0], v + dt * k1[1], q + dt * k1[2], om + dt * k1[3], T, tau, w)
            self.p = p + 0.5 * dt * (k1[0] + k2[0])
            self.v = v + 0.5 * dt * (k1[1] + k2[1])
            self.q = quat_normalize(q + 0.5 * dt * (k1[2] + k2[2]))
            self.om = om + 0.5 * dt * (k1[3] + k2[3])
        else:
            raise ValueError(integrator)
        self.a, self.f_b = self.forces(self.v, self.q, self.T, w)

    @property
    def R(self):
        return quat_to_rot(self.q)
