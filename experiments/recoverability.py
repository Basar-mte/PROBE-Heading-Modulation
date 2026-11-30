"""Recoverability-gated carouselling (exploratory; not yet part of the published pipeline).

Idea. With horizontal position carried as a filter state, the position error an optic-flow dropout leaves is
partly recovered when the flow returns: the velocity innovation at reacquisition reveals the body-fixed
specific-force error that caused it, and the cross-covariance maps it back onto position. What cannot be
recovered is the position variance conditioned on velocity, the Schur complement
    U = tr(P_pp - P_pv P_vv^-1 P_vp),
which the filter computes for free. Early in a dropout U grows slowly (a constant body-fixed error writes a
velocity signature from which its position error is recovered), so a heading excursion buys little; later the
slow attitude error decorrelates (tau = 5 s), U grows fast and carouselling pays. The rule therefore holds the
course at the start of a dropout and starts a moment-nulling carousel only once U has grown by theta since the
dropout began.

Moment-nulling carousel: track m1 = int exp(i psi) dt and m2 = int m1 dt from the trigger; every tick pick the
heading offset in [-A, A] minimising |m2 + h m1 + h^2/2 u|^2 (u the unit heading vector) and follow it under the
yaw rate (4 rad/s) and acceleration (20 rad/s^2) caps.

Usage
  python -u experiments/recoverability.py diag            # growth of U in dropouts (calibrates theta)
  python -u experiments/recoverability.py tune [workers]  # training flights 9000-9001, 2 x 48
  python -u experiments/recoverability.py eval [workers]  # held-out flights 777-778, 2 x 96 (paired with results/eval)
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from multiprocessing import Pool

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))
OUT = os.path.join(ROOT, "results", "recover")
SETTLE = 1.0
IVS, IPS = slice(0, 2), slice(14, 16)


def unrecoverable(P):
    """tr(P_pp - P_pv P_vv^-1 P_vp) for a (N, 16, 16) covariance."""
    import numpy as np
    Ppp, Ppv, Pvv = P[:, IPS, IPS], P[:, IPS, IVS], P[:, IVS, IVS]
    X = np.linalg.solve(Pvv, np.swapaxes(Ppv, 1, 2))
    return np.trace(Ppp - Ppv @ X, axis1=1, axis2=2)


def make_probe(sim, mode, A_deg=120.0, theta=0.0, T_on=0.0, rate_cap=4.0, acc_cap=20.0, h=1.0, kp=6.0):
    """Tick-rate heading generator layered on the standard probe signal.
    mode 'mn'   : moment-nulling carousel from the dropout onset (theta = 0).
    mode 'rgc'  : moment-nulling carousel once U has grown by theta since the dropout began.
    mode 'tgc'  : moment-nulling carousel once the dropout has lasted T_on seconds (time-gated ablation).
    mode 'rgs'  : like 'rgc' but a sinusoid of amplitude A at the fastest feasible frequency (waveform ablation)."""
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
            self.t_drop = np.zeros(N); self.t_on = np.zeros(N); self.prev_drop = np.zeros(N, bool)
            self.U0 = np.zeros(N); self.on = np.zeros(N, bool)
            self.on_ticks = 0

        def step(self, course, course_rate, n_hat):
            psi_ref, psi_rate_ref, d, dd, ddd = super().step(course, course_rate, n_hat)
            meas = sim.meas
            drop = ~meas["flow_valid"]
            start = drop & ~self.prev_drop
            self.t_drop = np.where(start, 0.0, self.t_drop + dt)
            if mode in ("rgc", "rgs"):
                U = unrecoverable(sim.est.P)
                self.U0 = np.where(start, U, self.U0)
                trig = drop & ~self.on & (U - self.U0 > theta)
            elif mode in ("tgc", "tgs"):
                trig = drop & ~self.on & (self.t_drop >= T_on)
            else:
                trig = start.copy()
            self.on = np.where(drop, self.on | trig, False)
            self.m1 = np.where(trig, 0.0, self.m1); self.m2 = np.where(trig, 0.0, self.m2)
            self.t_on = np.where(trig, 0.0, self.t_on + dt)
            u = np.exp(1j * meas["psi_odom"])
            self.m1 = self.m1 + dt * u
            self.m2 = self.m2 + dt * self.m1
            if mode in ("rgs", "tgs"):
                tgt = np.where(self.on, A * np.sin(om_sin * self.t_on), 0.0)
            else:
                uc = np.exp(1j * (course[:, None] + grid[None, :]))
                m2p = self.m2[:, None] + h * self.m1[:, None] + 0.5 * h * h * uc
                tgt = np.where(self.on, grid[np.argmin(np.abs(m2p) ** 2, axis=1)], 0.0)
            des = np.clip(kp * (tgt - self.off), -rate_cap, rate_cap)
            self.off_rate = self.off_rate + np.clip(des - self.off_rate, -acc_cap * dt, acc_cap * dt)
            self.off = self.off + self.off_rate * dt
            self.prev_drop = drop
            self.on_ticks += int(self.on.sum())
            return psi_ref + self.off, psi_rate_ref + self.off_rate, d, dd, ddd

    return TickProbe()


def fly(task, seeds, n_env):
    """Run one configuration on the given env seeds; return per-episode metrics (incl. settled drift, return)."""
    import numpy as np
    import probe.sim as S
    if task["est"] == "pos":
        from scope_newidea import make_pos_ukf
        S.WindUKF = make_pos_ukf()
    from probe.env import ProbeEnv
    from probe.baselines import Never, DropoutDither
    rows = {}
    for sd in seeds:
        pol = DropoutDither(task["A"]) if task["pol"] == "dropdither" else Never()
        env = ProbeEnv(n_env, seed=sd, rule=pol, action_mode="rule")
        env.reset()
        sim = env.sim
        if "probe" in task:
            sim.probe = make_probe(sim, **task["probe"])
        N = env.N
        st = dict(e0=np.zeros((N, 2)), pend=np.zeros(N, bool), tp=np.zeros(N), settled=np.zeros(N))
        orig_tick = sim.tick

        def tick():
            out = orig_tick()
            e, s, en = out["e_p"], out["starting"], out["ending"]
            rec = st["pend"] & (s | (st["tp"] - sim.dt <= 0))
            st["settled"] += np.where(rec, np.linalg.norm(e - st["e0"], axis=1), 0.0)
            st["pend"] &= ~rec
            st["tp"] = np.where(st["pend"], st["tp"] - sim.dt, st["tp"])
            st["e0"] = np.where(s[:, None], e, st["e0"])
            st["pend"] |= en
            st["tp"] = np.where(en, SETTLE, st["tp"])
            return out

        sim.tick = tick
        ret = np.zeros(N); done = False
        while not done:
            _, r, c, done, info = env.step(np.zeros((N, 3)))
            ret += r
        e = sim.est.p_hat - sim.body.p[:, :2]
        st["settled"] += np.where(st["pend"] | sim.in_dropout, np.linalg.norm(e - st["e0"], axis=1), 0.0)
        ep = {k: np.asarray(v) for k, v in info["episode"].items()}
        ep["drift_settled"] = st["settled"]
        ep["ret"] = ret
        ep["seed"] = np.full(N, sd)
        for k, v in ep.items():
            rows.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in rows.items()}


# ---------------------------------------------------------------------------------------------------- diag
def diag():
    import numpy as np
    import probe.sim as S
    from scope_newidea import make_pos_ukf
    S.WindUKF = make_pos_ukf()
    from probe.env import ProbeEnv
    from probe.baselines import Never
    env = ProbeEnv(48, seed=9000, rule=Never(), action_mode="rule")
    env.reset()
    sim = env.sim
    N = env.N
    U0 = np.zeros(N); t = np.zeros(N); prev = np.zeros(N, bool); samples = []
    orig = sim.tick

    def tick():
        out = orig()
        U = unrecoverable(sim.est.P)
        drop = ~out["flow_valid"]
        s = drop & ~prev
        U0[:] = np.where(s, U, U0); t[:] = np.where(s, 0.0, t + sim.dt); prev[:] = drop
        for i in np.where(drop)[0]:
            samples.append((t[i], U[i] - U0[i]))
        return out

    sim.tick = tick
    done = False
    while not done:
        _, _, _, done, _ = env.step(np.zeros((N, 3)))
    a = np.array(samples)
    for lo, hi in [(0, 0.5), (0.5, 1), (1, 2), (2, 3), (3, 4), (4, 6), (6, 8), (8, 12), (12, 30)]:
        m = (a[:, 0] >= lo) & (a[:, 0] < hi)
        if m.any():
            q = np.percentile(a[m, 1], [10, 50, 90])
            print(f"t in dropout {lo:4.1f}-{hi:<4.1f} s  n={m.sum():6d}  dU p10 {q[0]:.2e}  median {q[1]:.2e}  p90 {q[2]:.2e}")


# ---------------------------------------------------------------------------------------------------- tune / eval
THETAS = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
TONS = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0]
AMPS = [60.0, 75.0, 90.0, 105.0, 120.0]


def tune_tasks():
    T = [dict(name="pos_never", est="pos", pol="never"),
         dict(name="pos_mn", est="pos", pol="never", probe=dict(mode="mn"))]
    T += [dict(name=f"pos_dropdither_A{int(a)}", est="pos", pol="dropdither", A=a) for a in AMPS]
    T += [dict(name=f"pos_rgc_th{th:g}", est="pos", pol="never", probe=dict(mode="rgc", theta=th)) for th in THETAS]
    T += [dict(name=f"pos_tgc_T{t:g}", est="pos", pol="never", probe=dict(mode="tgc", T_on=t)) for t in TONS]
    T += [dict(name=f"pos_rgs_th{th:g}", est="pos", pol="never", probe=dict(mode="rgs", theta=th)) for th in THETAS]
    return T


def _tune_one(task):
    import numpy as np
    t0 = time.time()
    r = fly(task, [9000, 9001], 48)
    row = dict(name=task["name"], task=task, loss=float(-r["ret"].mean()), drift=float(r["drift_total"].mean()),
               drift_settled=float(r["drift_settled"].mean()), path=float(r["path_rms"].mean()),
               heading=float(r["yaw_dev_rms_deg"].mean()), secs=time.time() - t0)
    json.dump(row, open(os.path.join(OUT, "tune", task["name"] + ".json"), "w"))
    return row


def _eval_one(task):
    from experiments.eval_policies import code_hash
    t0 = time.time()
    r = fly(task, [777, 778], 96)
    res = dict(name=task["name"], task=task, code=code_hash(), per_episode={k: v.tolist() for k, v in r.items()},
               secs=time.time() - t0)
    json.dump(res, open(os.path.join(OUT, "eval", task["name"] + ".json"), "w"))
    return task["name"], time.time() - t0


def selected():
    """Pick each family's parameter on the training flights by the tuning objective (minus mean return)."""
    rows = [json.load(open(os.path.join(OUT, "tune", f))) for f in os.listdir(os.path.join(OUT, "tune"))]
    best = {}
    for fam in ["pos_dropdither_A", "pos_rgc_th", "pos_tgc_T", "pos_rgs_th"]:
        cand = [r for r in rows if r["name"].startswith(fam)]
        best[fam] = min(cand, key=lambda r: r["loss"])
    return rows, best


def eval_tasks():
    _, best = selected()
    T = [dict(name="base_never", est="base", pol="never"),
         dict(name="base_dropdither", est="base", pol="dropdither", A=120.0),
         dict(name="pos_never", est="pos", pol="never"),
         dict(name="pos_mn", est="pos", pol="never", probe=dict(mode="mn"))]
    for fam, key in [("pos_dropdither_A", "pos_dropdither"), ("pos_rgc_th", "pos_rgc"), ("pos_tgc_T", "pos_tgc"),
                     ("pos_rgs_th", "pos_rgs")]:
        t = dict(best[fam]["task"]); t["name"] = key
        T.append(t)
    return T


# ---------------------------------------------------------------------------------------------------- round 2
# Selection on 192 training flights (seeds 9000-9001, 96 each) and one evaluation on fresh held-out seeds
# 779-780 that no design decision has seen (the scoping run used seed 777). The moment-nulling waveform is
# dropped (worse than the sinusoid when gated, on training flights); the gate drives a sinusoid.
TRAIN2, EVAL2, N2 = [9000, 9001], [779, 780], 96
THETAS2 = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
AMPS2 = [45.0, 60.0, 90.0, 120.0]
TONS2 = [1.0, 2.0, 3.0, 4.0, 6.0]


def tune2_tasks():
    T = [dict(name="pos_never", est="pos", pol="never")]
    T += [dict(name=f"pos_dropdither_A{int(a)}", est="pos", pol="dropdither", A=a) for a in AMPS2]
    T += [dict(name=f"pos_rgs_th{th:g}", est="pos", pol="never", probe=dict(mode="rgs", theta=th)) for th in THETAS2]
    T += [dict(name=f"pos_tgs_T{t:g}", est="pos", pol="never", probe=dict(mode="tgs", T_on=t)) for t in TONS2]
    return T


def _tune2_one(task):
    t0 = time.time()
    r = fly(task, TRAIN2, N2)
    row = dict(name=task["name"], task=task, loss=float(-r["ret"].mean()), drift=float(r["drift_total"].mean()),
               drift_settled=float(r["drift_settled"].mean()), path=float(r["path_rms"].mean()),
               heading=float(r["yaw_dev_rms_deg"].mean()), secs=time.time() - t0,
               per_episode={k: v.tolist() for k, v in r.items()})
    json.dump(row, open(os.path.join(OUT, "tune2", task["name"] + ".json"), "w"))
    return row


def selected2():
    rows = [json.load(open(os.path.join(OUT, "tune2", f))) for f in os.listdir(os.path.join(OUT, "tune2"))]
    best = {fam: min([r for r in rows if r["name"].startswith(fam)], key=lambda r: r["loss"])
            for fam in ["pos_dropdither_A", "pos_rgs_th", "pos_tgs_T"]}
    return rows, best


def eval2_tasks():
    _, best = selected2()
    T = [dict(name="base_never", est="base", pol="never"),
         dict(name="base_dropdither", est="base", pol="dropdither", A=120.0),
         dict(name="pos_never", est="pos", pol="never"),
         dict(name="pos_dropdither120", est="pos", pol="dropdither", A=120.0)]
    for fam, key in [("pos_dropdither_A", "pos_dropdither"), ("pos_rgs_th", "pos_rgs"), ("pos_tgs_T", "pos_tgs")]:
        t = dict(best[fam]["task"]); t["name"] = key
        T.append(t)
    return T


def _eval2_one(task):
    from experiments.eval_policies import code_hash
    t0 = time.time()
    r = fly(task, EVAL2, N2)
    res = dict(name=task["name"], task=task, code=code_hash(), seeds=EVAL2, per_episode={k: v.tolist() for k, v in r.items()},
               secs=time.time() - t0)
    json.dump(res, open(os.path.join(OUT, "eval2", task["name"] + ".json"), "w"))
    return task["name"], time.time() - t0


if __name__ == "__main__":
    what = sys.argv[1]
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    if what == "diag":
        diag()
    elif what == "tune":
        os.makedirs(os.path.join(OUT, "tune"), exist_ok=True)
        todo = [t for t in tune_tasks() if not os.path.exists(os.path.join(OUT, "tune", t["name"] + ".json"))]
        print(f"{len(todo)} tuning tasks on {nw} workers", flush=True)
        with Pool(nw, maxtasksperchild=1) as p:
            for row in p.imap_unordered(_tune_one, todo):
                print(f"{row['name']:24s} loss {row['loss']:7.2f} drift {row['drift']:.3f} settled {row['drift_settled']:.3f}"
                      f" path {row['path']:.3f} heading {row['heading']:5.1f}  [{row['secs']:.0f}s]", flush=True)
        rows, best = selected()
        json.dump(dict(rows=rows, best={k: v["task"] for k, v in best.items()}), open(os.path.join(OUT, "tune.json"), "w"), indent=1)
        for k, v in best.items():
            print("selected", k, v["task"], f"loss {v['loss']:.2f}")
    elif what == "round2":
        os.makedirs(os.path.join(OUT, "tune2"), exist_ok=True)
        os.makedirs(os.path.join(OUT, "eval2"), exist_ok=True)
        todo = [t for t in tune2_tasks() if not os.path.exists(os.path.join(OUT, "tune2", t["name"] + ".json"))]
        print(f"{len(todo)} selection tasks (192 training flights each) on {nw} workers", flush=True)
        with Pool(nw, maxtasksperchild=1) as p:
            for row in p.imap_unordered(_tune2_one, todo):
                print(f"{row['name']:24s} loss {row['loss']:7.2f} drift {row['drift']:.3f} settled {row['drift_settled']:.3f}"
                      f" path {row['path']:.3f} heading {row['heading']:5.1f}  [{row['secs']:.0f}s]", flush=True)
        rows, best = selected2()
        json.dump(dict(best={k: v["task"] for k, v in best.items()},
                       rows=[{k: v for k, v in r.items() if k != "per_episode"} for r in rows]),
                  open(os.path.join(OUT, "tune2.json"), "w"), indent=1)
        for k, v in best.items():
            print("selected", k, v["task"], f"loss {v['loss']:.2f}", flush=True)
        todo = [t for t in eval2_tasks() if not os.path.exists(os.path.join(OUT, "eval2", t["name"] + ".json"))]
        print(f"{len(todo)} evaluation tasks on fresh seeds {EVAL2}", flush=True)
        with Pool(nw, maxtasksperchild=1) as p:
            for name, dt in p.imap_unordered(_eval2_one, todo):
                print(f"done {name} in {dt:.0f}s", flush=True)
    elif what == "eval":
        os.makedirs(os.path.join(OUT, "eval"), exist_ok=True)
        todo = [t for t in eval_tasks() if not os.path.exists(os.path.join(OUT, "eval", t["name"] + ".json"))]
        print(f"{len(todo)} evaluation tasks on {nw} workers", flush=True)
        with Pool(nw, maxtasksperchild=1) as p:
            for name, dt in p.imap_unordered(_eval_one, todo):
                print(f"done {name} in {dt:.0f}s", flush=True)
    print("ALL DONE", flush=True)
