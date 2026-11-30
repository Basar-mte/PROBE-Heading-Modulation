"""Crossover length between recovery and carouselling: closed form against the exact model (probe/recovery_theory.py).

For a grid of white-noise intensity q, slow attitude-error std se and correlation time tau, and dither amplitude A
(at the fastest feasible frequency), finds the dropout length beyond which dithering leaves less residual drift
after the reacquisition update than holding the course:
  - exact, with the simulator's onset uncertainty (sb = se0 = 0.03 m/s^2) and with a large one;
  - the explicit formula T* (random-walk approximation, large onset uncertainty, averaged over the end phase).
Also: dependence on the onset uncertainty, the amplitude that minimises the expected residual over the held-out
dropout-length distribution (exp12) with and without recovery, and the training-flight amplitude ranking (tune2).
Writes results/exp15_crossover.json.
"""
import os, sys, json, itertools
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from multiprocessing import Pool
from probe.recovery_theory import residual_exact, T_star, T_star_lead, omega_max, crossover

ROOT = os.path.join(os.path.dirname(__file__), "..")
NOM = dict(q=0.0025, se=0.085, tau=5.0, sb=0.03, se0=0.03)
TT = np.arange(0.5, 24.01, 0.1)
DT = 0.04


def curves(q, se, tau, A_deg, sb, se0):
    A = np.radians(A_deg); om = omega_max(A)
    h = np.array([residual_exact(T, lambda t: 0 * t, sb, se, se0, tau, q, dt=DT)[0] for T in TT])
    d = np.array([residual_exact(T, lambda t: A * np.sin(om * t), sb, se, se0, tau, q, dt=DT)[0] for T in TT])
    return h, d, 2 * np.pi / om


def one(args):
    q, se, tau, A_deg = args
    A = np.radians(A_deg); om = omega_max(A)
    h, d, per = curves(q, se, tau, A_deg, NOM["sb"], NOM["se0"])
    hb, db, _ = curves(q, se, tau, A_deg, 1.0, NOM["se0"])
    return dict(q=q, se=se, tau=tau, A=A_deg, exact=crossover(h, d, TT, per), exact_large=crossover(hb, db, TT, per),
                explicit=T_star(A, om, se, tau, q), lead=T_star_lead(A, om, se, tau, q))


def onset(args):
    A_deg, sc = args
    h, d, per = curves(NOM["q"], NOM["se"], NOM["tau"], A_deg, sc, sc)
    return dict(A=A_deg, sc=sc, exact=crossover(h, d, TT, per))


def amp_curve(A_deg):
    """Per-dropout residual (recovery) and uncorrected variance (no recovery) for each held-out dropout length."""
    Ts = DROPS
    A = np.radians(A_deg); om = omega_max(A) if A_deg > 0 else 1.0
    psi = (lambda t: 0 * t) if A_deg == 0 else (lambda t: A * np.sin(om * t))
    r = [residual_exact(T, psi, NOM["sb"], NOM["se"], NOM["se0"], NOM["tau"], NOM["q"], dt=DT) for T in Ts]
    return A_deg, [x[0] for x in r], [x[1] for x in r]


ev = json.load(open(os.path.join(ROOT, "results", "exp12_recover_validation.json")))
DROPS = np.array([r["T"] for r in ev["never"] if r["T"] >= 0.3])

if __name__ == "__main__":
    grid = list(itertools.product([0.001, 0.0025, 0.0063], [0.05, 0.085, 0.15], [2.5, 5.0, 10.0], [60, 90, 120]))
    with Pool(10) as p:
        rows = p.map(one, grid)
        ons = p.map(onset, list(itertools.product([60, 90, 120], [0.0, 0.01, 0.02, 0.042, 0.08, 0.15, 0.3, 1.0])))
        amps = p.map(amp_curve, [0, 30, 45, 60, 75, 90, 105, 120])
    R = {k: np.array([r[k] for r in rows]) for k in ["exact", "exact_large", "explicit", "lead"]}
    ok = np.isfinite(R["exact"]) & np.isfinite(R["explicit"])
    lr = lambda a, b: np.log(a[ok]) - np.log(b[ok])
    stats = dict(n=int(ok.sum()),
                 corr_log=float(np.corrcoef(np.log(R["explicit"][ok]), np.log(R["exact"][ok]))[0, 1]),
                 ratio_median=float(np.exp(np.median(lr(R["explicit"], R["exact"])))),
                 ratio_iqr=[float(np.exp(np.percentile(lr(R["explicit"], R["exact"]), 25))),
                            float(np.exp(np.percentile(lr(R["explicit"], R["exact"]), 75)))],
                 abs_err_median=float(np.median(np.abs(R["explicit"][ok] / R["exact"][ok] - 1))),
                 abs_err_max=float(np.max(np.abs(R["explicit"][ok] / R["exact"][ok] - 1))),
                 corr_log_large=float(np.corrcoef(np.log(R["explicit"][ok]), np.log(R["exact_large"][ok]))[0, 1]),
                 ratio_median_large=float(np.exp(np.median(lr(R["explicit"], R["exact_large"])))))
    # log-log slopes of the exact crossover against each parameter (others at every grid value), vs the formula's
    X = np.column_stack([np.log([r["q"] for r in rows]), np.log([r["se"] for r in rows]), np.log([r["tau"] for r in rows])])
    Aidx = np.array([r["A"] for r in rows])
    slopes = {}
    for nm, Y in [("exact", R["exact"]), ("explicit", R["explicit"]), ("exact_large", R["exact_large"])]:
        m = np.isfinite(Y)
        Xd = np.column_stack([X[m], np.stack([(Aidx[m] == a).astype(float) for a in (60, 90, 120)], 1)])
        coef = np.linalg.lstsq(Xd, np.log(Y[m]), rcond=None)[0]
        slopes[nm] = dict(q=float(coef[0]), se=float(coef[1]), tau=float(coef[2]))
    # amplitude: expected per-dropout residual over the held-out length distribution
    amp = {int(a): dict(res=float(np.mean(r)), unc=float(np.mean(u)), res_long=float(np.mean(np.array(r)[DROPS >= 6])),
                        res_short=float(np.mean(np.array(r)[DROPS < 6]))) for a, r, u in amps}
    t2 = json.load(open(os.path.join(ROOT, "results", "recover", "tune2.json")))["rows"]
    train = {r["name"]: dict(drift_settled=r["drift_settled"], loss=r["loss"], heading=r["heading"]) for r in t2
             if r["name"].startswith("pos_dropdither_A") or r["name"] == "pos_never"}
    nom = {a: next(r for r in rows if r["q"] == 0.0025 and r["se"] == 0.085 and r["tau"] == 5.0 and r["A"] == a) for a in (60, 90, 120)}
    out = dict(grid=rows, stats=stats, slopes=slopes, onset=ons, amplitude=amp, train=train, nominal=nom,
               n_drops=int(len(DROPS)), TT=[float(TT[0]), float(TT[-1])])
    json.dump(out, open(os.path.join(ROOT, "results", "exp15_crossover.json"), "w"), indent=1)
    print("nominal:", {a: {k: round(v, 2) for k, v in r.items() if k in ("exact", "exact_large", "explicit", "lead")} for a, r in nom.items()})
    print("stats:", json.dumps(stats, indent=0))
    print("slopes (formula: q 1/4, se -1/2, tau 1/4 at leading order):", json.dumps(slopes))
    print("onset uncertainty:", [(o["A"], o["sc"], round(o["exact"], 2)) for o in ons])
    print("amplitude (mean residual per dropout, mean uncorrected):")
    for a, v in amp.items():
        print(f"   A={a:3d}  recovered {v['res']:.4f} (short {v['res_short']:.4f}, long {v['res_long']:.4f})  uncorrected {v['unc']:.4f}")
    print("training flights (position-state filter):", {k: round(v["drift_settled"], 3) for k, v in train.items()})
