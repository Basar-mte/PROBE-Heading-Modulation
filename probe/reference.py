"""Waypoint path reference with a smooth carrot and nose-forward heading."""
import numpy as np
from .mathutil import wrap_angle


def random_waypoints(N, M, rng, box=3.5, min_seg=2.0, start=None, turn_max=np.radians(120), turn_min=np.radians(15), min_total=None):
    """Random polylines in a square arena; consecutive waypoints at least
    min_seg apart and turn angles between turn_min and turn_max (nose-forward
    flight cannot reverse on the spot)."""
    if min_total is not None:
        M = max(M, int(np.ceil(min_total / min_seg)) + 2)
    wps = np.zeros((N, M, 2))
    for i in range(N):
        wps[i, 0] = np.zeros(2) if start is None else start[i]
        for j in range(1, M):
            ok = False
            for _ in range(500):
                c = rng.uniform(-box, box, size=2)
                d1 = c - wps[i, j - 1]
                if np.linalg.norm(d1) < min_seg:
                    continue
                if j >= 2:
                    d0 = wps[i, j - 1] - wps[i, j - 2]
                    ang = np.arccos(np.clip(np.dot(d0, d1) / (np.linalg.norm(d0) * np.linalg.norm(d1)), -1, 1))
                    if ang > turn_max or ang < turn_min:
                        continue
                ok = True
                break
            if not ok:  # fall back: continue roughly straight
                d0 = wps[i, j - 1] - wps[i, j - 2] if j >= 2 else np.array([1.0, 0.0])
                c = wps[i, j - 1] + min_seg * d0 / np.linalg.norm(d0)
            wps[i, j] = c
        if min_total is not None:
            # trim to the first waypoints that reach min_total path length (others continue straight)
            L = np.cumsum(np.linalg.norm(np.diff(wps[i], axis=0), axis=1))
            jmax = int(np.searchsorted(L, min_total)) + 1
            if jmax + 1 < M:
                d0 = wps[i, jmax] - wps[i, jmax - 1]
                d0 = d0 / np.linalg.norm(d0)
                for j in range(jmax + 1, M):
                    wps[i, j] = wps[i, j - 1] + min_seg * d0
    return wps


class PathReference:
    """Carrot moves along the polyline at constant speed; a critically damped
    second-order tracker smooths it into (p_ref, v_ref, a_ref). The heading
    reference is the course of v_ref (nose forward)."""

    def __init__(self, waypoints, speed, tau, height, course_rate_max=2.5):
        self.wp = np.asarray(waypoints, dtype=float)
        self.N, self.M, _ = self.wp.shape
        seg = self.wp[:, 1:] - self.wp[:, :-1]
        self.seg_len = np.linalg.norm(seg, axis=2)                      # (N, M-1)
        self.seg_dir = seg / np.maximum(self.seg_len[..., None], 1e-9)
        self.cum = np.concatenate([np.zeros((self.N, 1)), np.cumsum(self.seg_len, axis=1)], axis=1)
        self.total = self.cum[:, -1]
        self.speed = np.full(self.N, speed) if np.isscalar(speed) else np.asarray(speed, dtype=float)
        self.wn = 1.0 / tau
        self.height = height
        self.course_rate_max = course_rate_max
        self.s = np.zeros(self.N)
        self.p = np.concatenate([self.wp[:, 0], np.full((self.N, 1), height)], axis=1)
        self.v = np.zeros((self.N, 3))
        self.a = np.zeros((self.N, 3))
        self.course = np.arctan2(self.seg_dir[:, 0, 1], self.seg_dir[:, 0, 0])
        self.course_rate = np.zeros(self.N)
        self.idx = np.arange(self.N)

    def carrot(self, s):
        s = np.clip(s, 0.0, self.total)
        j = np.clip(np.sum(self.cum[:, 1:] <= s[:, None], axis=1), 0, self.M - 2)
        frac = s - self.cum[self.idx, j]
        pc = self.wp[self.idx, j] + self.seg_dir[self.idx, j] * frac[:, None]
        tc = self.seg_dir[self.idx, j]
        return pc, tc, j

    def step(self, dt):
        self.s = self.s + self.speed * dt
        pc, tc, j = self.carrot(self.s)
        moving = (self.s < self.total).astype(float)
        vc = self.speed[:, None] * tc * moving[:, None]
        pc3 = np.concatenate([pc, np.full((self.N, 1), self.height)], axis=1)
        vc3 = np.concatenate([vc, np.zeros((self.N, 1))], axis=1)
        a = self.wn ** 2 * (pc3 - self.p) + 2.0 * self.wn * (vc3 - self.v)
        self.v = self.v + a * dt
        self.p = self.p + self.v * dt
        self.a = a
        sp = np.linalg.norm(self.v[:, :2], axis=1)
        target = np.where(sp > 0.25, np.arctan2(self.v[:, 1], self.v[:, 0]), self.course)
        d = np.clip(wrap_angle(target - self.course), -self.course_rate_max * dt, self.course_rate_max * dt)
        self.course_rate = d / dt
        self.course = self.course + d
        return self.p, self.v, self.a, self.course, self.course_rate

    def segment_index(self):
        return self.carrot(self.s)[2]

    def dist_to_next_turn(self):
        pc, tc, j = self.carrot(self.s)
        return np.clip(self.cum[self.idx, np.minimum(j + 1, self.M - 1)] - self.s, 0.0, None)
