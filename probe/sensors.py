"""Sensor models: IMU, optic-flow deck (PMW3901 class), ToF height, floor texture.

Optic flow returns the body-frame horizontal velocity at the sensor location
(flow rate times height, gyro-compensated for rotation, as the Crazyflie
firmware does). Noise grows with poor texture, with height and with yaw rate;
the measurement is invalid (dropout) when the texture quality is below a
threshold or the yaw rate exceeds a limit. The sensor reports a texture
quality (squal) that degrades BEFORE the dropout because patches have soft
edges; this is what makes the dropout hazard predictable.
"""
import numpy as np
from .mathutil import quat_to_rot, rot_to_euler, euler_to_rot, mTv


class FloorMap:
    """Soft-edged low-texture patches on an otherwise textured floor."""

    def __init__(self, N, rng, box=4.0, n_patches=(2, 4), radius=(0.5, 1.3), depth=(0.7, 1.0), pmax=6,
                 exclude_origin=0.8, power=2.0):
        self.N = N
        self.pmax = pmax
        self.power = power
        self.c = np.zeros((N, pmax, 2))
        self.r = np.ones((N, pmax))
        self.d = np.zeros((N, pmax))
        for i in range(N):
            n = rng.integers(n_patches[0], n_patches[1] + 1)
            for j in range(n):
                for _ in range(50):
                    c = rng.uniform(-box, box, size=2)
                    if np.linalg.norm(c) > exclude_origin:
                        break
                self.c[i, j] = c
                self.r[i, j] = rng.uniform(*radius)
                self.d[i, j] = rng.uniform(*depth)

    def quality(self, pxy):
        """Texture quality in [0, 1] at horizontal positions pxy (N, 2)."""
        dvec = pxy[:, None, :] - self.c                       # (N, P, 2)
        dist = np.linalg.norm(dvec, axis=2) / self.r         # (N, P)
        q = np.prod(1.0 - self.d * np.exp(-dist ** self.power), axis=1)
        return np.clip(q, 0.0, 1.0)


class Sensors:
    def __init__(self, N, sp, rng, dt, yaw0=None):
        self.N = N
        self.sp = sp
        self.rng = rng
        self.dt = dt
        self.b_acc = rng.standard_normal((N, 2)) * sp.acc_bias0
        self.b_gyro = rng.standard_normal((N, 3)) * sp.gyro_bias
        self.s_gyro = self._draw_scale()
        self.lever = np.tile(np.asarray(sp.flow_lever_arm, dtype=float), (N, 1))
        self.psi_odom = np.zeros(N) if yaw0 is None else np.asarray(yaw0, dtype=float).copy()
        self.att_err = rng.standard_normal((N, 2)) * sp.att_slow_sigma
        self.k_resid = np.zeros((N, 2))      # k_true - k_cal of a drag-aware attitude filter (used when att_drag_residual)

    def reset_bias(self, yaw0):
        sp, rng, N = self.sp, self.rng, self.N
        self.b_acc = rng.standard_normal((N, 2)) * sp.acc_bias0
        self.b_gyro = rng.standard_normal((N, 3)) * sp.gyro_bias
        self.s_gyro = self._draw_scale()
        self.psi_odom = np.asarray(yaw0, dtype=float).copy()

    def _draw_scale(self):
        """Gyro scale-factor error per episode and axis. Drawn from a child generator seeded from the current state
        of the main stream, which is left untouched, so that switching it on keeps every other draw identical."""
        if self.sp.gyro_scale <= 0:
            return None
        st = self.rng.bit_generator.state['state']
        child = np.random.default_rng([int(st['state']) % (2 ** 63), int(st['inc']) % (2 ** 63), 4242])
        return child.standard_normal((self.N, 3)) * self.sp.gyro_scale

    def measure(self, body, floor, noise=True, v_air_b=None):
        sp, rng, N, dt = self.sp, self.rng, self.N, self.dt
        R = quat_to_rot(body.q)
        roll, pitch, yaw = rot_to_euler(R)
        # effective body-fixed horizontal specific-force offset absorbed by the attitude filter:
        # the accelerometer bias, plus the drag mis-modelled by a drag-aware filter with calibrated k
        b_eff = self.b_acc.copy()
        if sp.att_drag_residual and v_air_b is not None:
            b_eff = b_eff - self.k_resid * v_air_b[:, :2]
        nz = (lambda *s: rng.standard_normal(s)) if noise else (lambda *s: np.zeros(s))

        # IMU
        acc = body.f_b.copy()
        acc[:, :2] += self.b_acc
        acc += sp.acc_noise * nz(N, 3)
        om_s = body.om if self.s_gyro is None else body.om * (1.0 + self.s_gyro)
        gyro = om_s + self.b_gyro + sp.gyro_noise * nz(N, 3)
        if noise:
            self.b_acc = self.b_acc + sp.acc_bias_rw * np.sqrt(dt) * rng.standard_normal((N, 2))

        # Odometry yaw: integrate the (biased, noisy) gyro through the attitude kinematics
        cr, sr = np.cos(roll), np.sin(roll)
        cp = np.maximum(np.cos(pitch), 1e-3)
        psi_dot_meas = (gyro[:, 1] * sr + gyro[:, 2] * cr) / cp
        self.psi_odom = self.psi_odom + psi_dot_meas * dt

        # Attitude estimate used by estimator and controller. An IMU-only
        # complementary filter takes the low-passed specific force as the
        # gravity direction; in steady flight f_b = g R^T e3 + b, so the
        # horizontal accelerometer bias b is absorbed as a body-fixed tilt
        # error eps = (b_y/g, -b_x/g, 0): R_hat = R exp(eps^). This is why
        # the bias cannot be separated from the wind at constant heading.
        g = 9.81
        if noise:
            a_s = np.exp(-dt / sp.att_slow_tau)
            self.att_err = a_s * self.att_err + sp.att_slow_sigma * np.sqrt(1 - a_s * a_s) * rng.standard_normal((N, 2))
        eps_x = b_eff[:, 1] / g + sp.attitude_noise * nz(N) + self.att_err[:, 0]
        eps_y = -b_eff[:, 0] / g + sp.attitude_noise * nz(N) + self.att_err[:, 1]
        E = euler_to_rot(eps_x, eps_y, np.zeros(N))           # small body-frame rotation
        R_true_odom = euler_to_rot(roll, pitch, self.psi_odom)
        R_hat = np.matmul(R_true_odom, E)

        # Optic flow (body velocity at the sensor, gyro compensated for rotation)
        v_b = mTv(R, body.v)
        om_z = body.om[:, 2]
        v_s = v_b[:, :2].copy()
        v_s[:, 0] += -om_z * self.lever[:, 1]
        v_s[:, 1] += om_z * self.lever[:, 0]
        qtex = floor.quality(body.p[:, :2])
        squal = np.clip(qtex + sp.squal_noise * nz(N), 0.0, 1.0)
        valid = (qtex > sp.flow_quality_th) & (np.abs(om_z) < sp.flow_yaw_rate_max)
        h = np.maximum(body.p[:, 2], 0.1)
        sigma = sp.flow_noise * np.sqrt(1.0 + (om_z / sp.flow_yaw_rate_c) ** 2) * (1.0 + 1.5 * (1.0 - qtex)) * h
        flow = v_s + sigma[:, None] * nz(N, 2)
        height = body.p[:, 2] + sp.height_noise * nz(N)
        # the noise level a real deck would report: same model, but from the noisy quality, height and gyro
        sigma_hat = sp.flow_noise * np.sqrt(1.0 + (gyro[:, 2] / sp.flow_yaw_rate_c) ** 2) * (1.0 + 1.5 * (1.0 - squal)) * np.maximum(height, 0.1)
        return dict(acc=acc, gyro=gyro, flow=flow, flow_valid=valid, flow_sigma=sigma, flow_sigma_hat=sigma_hat, squal=squal,
                    qtex=qtex, height=height, R_hat=R_hat, psi_odom=self.psi_odom.copy(), yaw_true=yaw, om_z=om_z)
