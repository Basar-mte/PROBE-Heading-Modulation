"""Wind field: mean vector plus first-order Gauss-Markov gusts.

The first-order Gauss-Markov process is exactly the Dryden longitudinal
turbulence form (MIL-F-8785C), whose transfer function is first order with
time constant L_u / V. For a hovering nano-quadrotor at 1 m height the
Dryden length scale gives correlation times of a few seconds, which is the
range used here (tau_w in 1 to 10 s).
"""
import numpy as np


def _arr(x, N):
    x = np.asarray(x, dtype=float)
    if x.ndim == 0:
        return np.full(N, float(x))
    assert x.shape[0] == N
    return x.copy()


class Wind:
    def __init__(self, N, rng, mean_speed=1.5, mean_dir=0.0, sigma_g=0.4, tau_w=4.0,
                 veer_rate=0.0, step_time=-1.0, step_angle=0.0):
        self.N = N
        self.rng = rng
        self.speed = _arr(mean_speed, N)
        self.dir = _arr(mean_dir, N)
        self.sg = _arr(sigma_g, N)
        self.tau = _arr(tau_w, N)
        self.veer = _arr(veer_rate, N)
        self.step_time = _arr(step_time, N)
        self.step_angle = _arr(step_angle, N)
        self.stepped = np.zeros(N, dtype=bool)
        self.g = rng.standard_normal((N, 2)) * self.sg[:, None]
        self.t = 0.0

    def step(self, dt):
        a = np.exp(-dt / self.tau)
        self.g = a[:, None] * self.g + (self.sg * np.sqrt(1.0 - a * a))[:, None] * self.rng.standard_normal((self.N, 2))
        if np.any(self.veer > 0):
            self.dir = self.dir + self.veer * np.sqrt(dt) * self.rng.standard_normal(self.N)
        self.t += dt
        do_step = (self.step_time > 0) & (self.t >= self.step_time) & (~self.stepped)
        if np.any(do_step):
            self.dir = np.where(do_step, self.dir + self.step_angle, self.dir)
            self.stepped |= do_step

    @property
    def mean(self):
        return np.stack([self.speed * np.cos(self.dir), self.speed * np.sin(self.dir)], axis=1)

    def value(self):
        """Horizontal wind in the world frame, shape (N, 3) with zero vertical component."""
        w = self.mean + self.g
        return np.concatenate([w, np.zeros((self.N, 1))], axis=1)

    def value2(self):
        return self.mean + self.g
