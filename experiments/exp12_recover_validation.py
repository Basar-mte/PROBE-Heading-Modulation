"""Validation of recoverability: per optic-flow dropout, compare what the position-state filter predicts with
what happens, on the held-out mixed-domain episodes (seeds 777, 778; 2 x 96).

Per dropout (start t0, reacquisition t1, settled reading ts = t1 + 1 s or the next dropout's start):
  T          duration t1 - t0
  pre2       |e_p(t1-) - e_p(t0)|^2   squared drift just before the flow returns (what the original filter keeps)
  set2       |e_p(ts) - e_p(t0)|^2    squared settled drift (after the reacquisition update has acted)
  dPpp       tr P_pp(ts) - tr P_pp(t0)   the filter's predicted variance of the settled drift
  dPpp_pre   tr P_pp(t1-) - tr P_pp(t0)  the filter's predicted variance just before reacquisition
  dU         U(t1-) - U(t0), U = tr(P_pp - P_pv P_vv^-1 P_vp): predicted unrecoverable variance
Policies: never probing and the selected dropout dither (both with the position-state filter).
Writes results/exp12_recover_validation.json.
Usage: python -u experiments/exp12_recover_validation.py [n_workers]
"""
import os, sys, json, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from multiprocessing import Pool

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "exp12_recover_validation.json")


def run(job):
    import numpy as np
    from probe.env import ProbeEnv
    from probe.baselines import Never, DropoutDither
    from probe.estimator import IP
    pol_name, seed = job
    A = json.load(open(os.path.join(ROOT, "results", "recover", "tune2.json")))["best"]["pos_dropdither_A"]["A"]
    pol = Never() if pol_name == "never" else DropoutDither(A)
    env = ProbeEnv(96, seed=seed, rule=pol, action_mode="rule", estimator="ukf_pos")
    env.reset()
    sim = env.sim
    N, dt = env.N, sim.dt
    S = dict(e0=np.zeros((N, 2)), P0=np.zeros(N), U0=np.zeros(N), t0=np.zeros(N), pre=np.zeros((N, 2)), Ppre=np.zeros(N),
             Upre=np.zeros(N), t1=np.zeros(N), pend=np.zeros(N, bool), tp=np.zeros(N), prev_valid=np.ones(N, bool),
             e_last=np.zeros((N, 2)), P_last=np.zeros(N), U_last=np.zeros(N))
    rec = []
    orig = sim.tick

    def trP():
        return np.trace(sim.est.P[:, IP, IP], axis1=1, axis2=2)

    def tick():
        out = orig()
        e = out["e_p"]; P = trP(); U = sim.est.unrecoverable()
        st, en = out["starting"], out["ending"]
        # settled reading for pending dropouts
        r = S["pend"] & (st | (S["tp"] - dt <= 0))
        for i in np.where(r)[0]:
            rec.append(dict(T=float(S["t1"][i] - S["t0"][i]), pre2=float(np.sum((S["pre"][i] - S["e0"][i]) ** 2)),
                            set2=float(np.sum((e[i] - S["e0"][i]) ** 2)), dPpp=float(P[i] - S["P0"][i]),
                            dPpp_pre=float(S["Ppre"][i] - S["P0"][i]), dU=float(S["Upre"][i] - S["U0"][i])))
        S["pend"] &= ~r
        S["tp"] = np.where(S["pend"], S["tp"] - dt, S["tp"])
        # dropout start: the values at the start tick (after its update) are the reference
        S["e0"] = np.where(st[:, None], e, S["e0"]); S["P0"] = np.where(st, P, S["P0"]); S["U0"] = np.where(st, U, S["U0"])
        S["t0"] = np.where(st, sim.t, S["t0"])
        # reacquisition: the values of the previous tick are the pre-correction state
        S["pre"] = np.where(en[:, None], S["e_last"], S["pre"]); S["Ppre"] = np.where(en, S["P_last"], S["Ppre"])
        S["Upre"] = np.where(en, S["U_last"], S["Upre"]); S["t1"] = np.where(en, sim.t, S["t1"])
        S["pend"] |= en
        S["tp"] = np.where(en, sim.SETTLE, S["tp"])
        S["e_last"], S["P_last"], S["U_last"] = e.copy(), P.copy(), U.copy()
        return out

    sim.tick = tick
    done = False
    while not done:
        _, _, _, done, _ = env.step(np.zeros((N, 3)))
    return pol_name, seed, rec


if __name__ == "__main__":
    import numpy as np
    t0 = time.time()
    jobs = [(p, s) for p in ["never", "dropdither"] for s in [777, 778]]
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    res = {}
    with Pool(nw, maxtasksperchild=1) as p:
        for name, seed, rec in p.imap_unordered(run, jobs):
            res.setdefault(name, []).extend(rec)
            print(f"done {name} seed {seed}: {len(rec)} dropouts [{time.time() - t0:.0f}s]", flush=True)
    json.dump(res, open(OUT, "w"))
    for name, rec in res.items():
        a = {k: np.array([r[k] for r in rec]) for k in rec[0]}
        m = a["T"] > 0.3
        print(f"\n{name}: {m.sum()} dropouts")
        print(f"  recovered share of squared drift: 1 - sum(set2)/sum(pre2) = {1 - a['set2'][m].sum() / a['pre2'][m].sum():.3f}")
        print(f"  calibration sum(set2)/sum(dPpp) = {a['set2'][m].sum() / a['dPpp'][m].sum():.2f};  "
              f"sum(pre2)/sum(dPpp_pre) = {a['pre2'][m].sum() / a['dPpp_pre'][m].sum():.2f}")
        for lo, hi in [(0.3, 2), (2, 4), (4, 6), (6, 10), (10, 60)]:
            b = m & (a["T"] >= lo) & (a["T"] < hi)
            if b.any():
                print(f"  T {lo:4.1f}-{hi:<4} n={b.sum():3d}  pre RMS {np.sqrt(a['pre2'][b].mean()):.3f}  settled RMS {np.sqrt(a['set2'][b].mean()):.3f}"
                      f"  predicted RMS {np.sqrt(a['dPpp'][b].mean()):.3f}  recovered {1 - a['set2'][b].sum() / a['pre2'][b].sum():.2f}"
                      f"  unrecoverable share dU/dPpp_pre {a['dU'][b].sum() / a['dPpp_pre'][b].sum():.2f}")
