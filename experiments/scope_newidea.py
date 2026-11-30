"""Scoping experiment for a new probing mechanism (not part of the published pipeline).

Questions
  Q1  Headroom in carouselling: the dropout-only dither reacts at the 0.5 s decision rate and ramps its
      amplitude at 2 rad/s, so the first ~1 s of each dropout (the most heavily weighted part of the
      position kernel, int (T - t) R(psi) beta dt) is barely modulated. Does a tick-rate reaction
      (instant sinusoid) or a moment-nulling heading law do better?
  Q2  Reviewer threat: the filter integrates position outside its state, so the position error a dropout
      leaves is never corrected when the flow returns. A filter with position states corrects it through
      the position-velocity-bias cross-covariance. How much drift does that remove, with and without a
      dither, and does probing right after reacquisition (to refine the bias that corrupted the past
      dropout) add anything?

Every variant flies the same 96 held-out episodes (seed 777), paired with results/eval/never.json.
Drift is reported two ways: at the reacquisition tick (the paper's definition) and settled, 1 s after
reacquisition, so that a filter that keeps correcting after the flow returns is credited fairly.

Usage: python -u experiments/scope_newidea.py [n_workers]
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from multiprocessing import Pool

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "scope_newidea")
SETTLE = 1.0


# ---------------------------------------------------------------------------------------------- estimator
def make_pos_ukf():
    import numpy as np
    from probe.estimator import WindUKF, IV, IG, IE, IWM, IK, IB
    IP = slice(14, 16)

    class PosWindUKF(WindUKF):
        """WindUKF with horizontal position as two extra states (p' = v), so that the flow update at
        reacquisition corrects the position through the cross-covariance built up during the dropout."""
        n = 16

        def reset(self, v0=None, p0=None, k0=None, r0=None):
            if self.P0.shape[0] == 14:
                P0 = np.zeros((16, 16)); P0[:14, :14] = self.P0; P0[14, 14] = P0[15, 15] = 1e-4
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

    return PosWindUKF


# ---------------------------------------------------------------------------------------------- probe signal
def make_probe(sim, mode, A_deg=120.0, rate_cap=4.0, acc_cap=20.0, h=1.0, lam=0.0, kp=6.0):
    """Tick-rate carouselling generator layered on the standard probe signal.
    mode 'inst_sin' : at the first tick of a dropout start A sin(omega (t - t0)) at full amplitude.
    mode 'mn'       : moment-nulling. Track m1 = int exp(i psi) dt and m2 = int m1 dt from the dropout onset
                      (the position error a body-fixed error beta leaves is beta * m2 in complex notation);
                      every tick pick the heading offset in [-A, A] that minimises |m2 + h m1 + h^2/2 u|^2
                      + lam psi^2 h, then follow it under the yaw rate and acceleration caps."""
    import numpy as np
    from probe.controller import ProbeSignal
    N, dt = sim.N, sim.dt
    A = np.radians(A_deg)
    om_sin = min(np.pi, rate_cap / A, np.sqrt(acc_cap / A))
    grid = np.radians(np.arange(-A_deg, A_deg + 0.1, 10.0))

    class TickProbe(ProbeSignal):
        def __init__(self):
            super().__init__(N, dt)
            self.off = np.zeros(N); self.off_rate = np.zeros(N)
            self.m1 = np.zeros(N, complex); self.m2 = np.zeros(N, complex)
            self.t_drop = np.zeros(N); self.prev_drop = np.zeros(N, bool)

        def step(self, course, course_rate, n_hat):
            psi_ref, psi_rate_ref, d, dd, ddd = super().step(course, course_rate, n_hat)
            meas = sim.meas
            drop = ~meas["flow_valid"]
            start = drop & ~self.prev_drop
            self.m1 = np.where(start, 0.0, self.m1); self.m2 = np.where(start, 0.0, self.m2)
            self.t_drop = np.where(start, 0.0, self.t_drop + dt)
            u = np.exp(1j * meas["psi_odom"])
            self.m1 = self.m1 + dt * u
            self.m2 = self.m2 + dt * self.m1
            if mode == "inst_sin":
                tgt = A * np.sin(om_sin * self.t_drop)
                tgt_rate = A * om_sin * np.cos(om_sin * self.t_drop)
                # in dropout: follow the sinusoid exactly (controller absorbs the initial rate step)
                dec_rate = np.clip(kp * (0.0 - self.off), -rate_cap, rate_cap)
                new_rate = np.where(drop, tgt_rate, self.off_rate + np.clip(dec_rate - self.off_rate, -acc_cap * dt, acc_cap * dt))
                new_off = np.where(drop, tgt, self.off + new_rate * dt)
                self.off, self.off_rate = new_off, new_rate
            else:
                uc = np.exp(1j * (course[:, None] + grid[None, :]))
                m2p = self.m2[:, None] + h * self.m1[:, None] + 0.5 * h * h * uc
                cost = np.abs(m2p) ** 2 + lam * grid[None, :] ** 2 * h
                tgt = np.where(drop, grid[np.argmin(cost, axis=1)], 0.0)
                des = np.clip(kp * (tgt - self.off), -rate_cap, rate_cap)
                self.off_rate = self.off_rate + np.clip(des - self.off_rate, -acc_cap * dt, acc_cap * dt)
                self.off = self.off + self.off_rate * dt
            self.prev_drop = drop
            return psi_ref + self.off, psi_rate_ref + self.off_rate, d, dd, ddd

    return TickProbe()


# ---------------------------------------------------------------------------------------------- policies
class PostProbe:
    """Never probe, except a dither of A_post for T_post seconds after every reacquisition of the flow
    (to refine the bias that corrupted the dropout just ended); optionally the dropout-only dither too."""
    name = "postprobe"

    def __init__(self, A_post=60.0, T_post=3.0, A_drop=0.0):
        import numpy as np
        self.A_post, self.T_post, self.A_drop = np.radians(A_post), T_post, np.radians(A_drop)

    def __call__(self, env):
        import numpy as np
        N = env.N
        valid = env.last_out["flow_valid"]
        if env.step_i == 0 or not hasattr(self, "prev"):
            self.prev = np.ones(N, bool); self.t_since = np.full(N, 1e9)
        reacq = valid & ~self.prev
        self.t_since = np.where(reacq, 0.0, self.t_since + env.decision_dt)
        self.prev = valid.copy()
        post = valid & (self.t_since < self.T_post)
        A = np.where(post, self.A_post, np.where(valid, 0.0, self.A_drop))
        Amax = max(self.A_post, self.A_drop, 1e-6)
        om = min(np.pi, env.yaw_rate_cap / Amax, np.sqrt(env.yaw_acc_cap / Amax))
        return A, np.full(N, om), np.zeros(N)


# ---------------------------------------------------------------------------------------------- runner
def tasks():
    return [
        dict(name="base_never", est="base", pol="never"),
        dict(name="base_dropdither", est="base", pol="dropdither"),
        dict(name="base_instsin", est="base", pol="never", probe=dict(mode="inst_sin")),
        dict(name="base_mn", est="base", pol="never", probe=dict(mode="mn")),
        dict(name="pos_never", est="pos", pol="never"),
        dict(name="pos_dropdither", est="pos", pol="dropdither"),
        dict(name="pos_postprobe", est="pos", pol="postprobe"),
        dict(name="pos_mn", est="pos", pol="never", probe=dict(mode="mn")),
        dict(name="pos_dropdither_post", est="pos", pol="dropdither_post"),
    ]


def run(task):
    import numpy as np
    import probe.sim as S
    if task["est"] == "pos":
        S.WindUKF = make_pos_ukf()
    from probe.env import ProbeEnv
    from probe.baselines import Never, DropoutDither
    from experiments.eval_policies import code_hash
    pol = dict(never=Never(), dropdither=DropoutDither(120.0), postprobe=PostProbe(),
               dropdither_post=PostProbe(A_drop=120.0))[task["pol"]]
    t0 = time.time()
    env = ProbeEnv(96, seed=777, rule=pol, action_mode="rule")
    obs = env.reset()
    sim = env.sim
    if "probe" in task:
        sim.probe = make_probe(sim, **task["probe"])
    N = env.N
    e0 = np.zeros((N, 2)); pend = np.zeros(N, bool); t_pend = np.zeros(N)
    settled = np.zeros(N); n_settled = np.zeros(N)
    orig_tick = sim.tick

    def tick():
        nonlocal e0, pend, t_pend, settled, n_settled
        out = orig_tick()
        e = out["e_p"]
        st, en = out["starting"], out["ending"]
        rec = pend & (st | (t_pend - sim.dt <= 0))
        settled += np.where(rec, np.linalg.norm(e - e0, axis=1), 0.0); n_settled += rec
        pend = pend & ~rec
        t_pend = np.where(pend, t_pend - sim.dt, t_pend)
        e0 = np.where(st[:, None], e, e0)
        pend = pend | en
        t_pend = np.where(en, SETTLE, t_pend)
        return out

    sim.tick = tick
    done = False
    while not done:
        obs, r, c, done, info = env.step(np.zeros((N, 3)))
    e = sim.est.p_hat - sim.body.p[:, :2]
    open_ = pend | sim.in_dropout
    settled += np.where(open_, np.linalg.norm(e - e0, axis=1), 0.0)
    ep = {k: np.asarray(v).tolist() for k, v in info["episode"].items()}
    ep["drift_settled"] = settled.tolist()
    res = dict(name=task["name"], task=task, code=code_hash(), per_episode=ep, secs=time.time() - t0)
    json.dump(res, open(os.path.join(OUT, task["name"] + ".json"), "w"))
    return task["name"], time.time() - t0


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    todo = [t for t in tasks() if not os.path.exists(os.path.join(OUT, t["name"] + ".json"))]
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 9
    print(f"{len(todo)} tasks on {nw} workers", flush=True)
    with Pool(nw, maxtasksperchild=1) as p:
        for name, dt in p.imap_unordered(run, todo):
            print(f"done {name} in {dt:.0f}s", flush=True)
    print("ALL DONE", flush=True)
