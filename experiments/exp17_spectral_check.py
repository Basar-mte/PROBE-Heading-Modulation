"""Convergence of the spectral carouselling law (Proposition 3) against the exact Gauss-Markov kernel, and the
exploratory tail analysis without the flight that starts inside a dropout. Writes results/exp17_spectral_check.json."""
import os, sys, json, math
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from probe.recovery_theory import residual_exact

Q, SE, TAU, R = 0.0025, 0.085, 5.0, 4.0
S0 = 2 * SE ** 2 * TAU
out = {"hold": [], "spin": []}
for T, dt in [(45, 0.05), (90, 0.05), (180, 0.1), (360, 0.2)]:
    v, vp = residual_exact(T, lambda t: 0 * t, 0.0, SE, SE, TAU, Q, dt=dt)
    out["hold"].append(dict(T=T, after_ratio=v / ((Q + S0) * T ** 3 / 12), before_ratio=vp / ((Q + S0) * T ** 3 / 3)))
for T, dt in [(45, 0.02), (90, 0.02), (180, 0.04)]:
    qe = S0 / (1 + (R * TAU) ** 2)
    v, vp = residual_exact(T, lambda t: R * t, 0.0, SE, SE, TAU, Q, dt=dt)
    v0, vp0 = residual_exact(T, lambda t: R * t, 0.0, SE, SE, TAU, 1e-12, dt=dt)     # carouselled part alone
    out["spin"].append(dict(T=T, after_ratio=v / ((Q + qe) * T ** 3 / 12), before_ratio=vp / ((Q + qe) * T ** 3 / 3),
                            carouselled_after_ratio=v0 / (qe * T ** 3 / 12), carouselled_before_ratio=vp0 / (qe * T ** 3 / 3)))
for k, rows in out.items():
    for r in rows:
        print(k, {a: round(b, 4) for a, b in r.items()})

# exploratory: CVaR_0.9 of the task cost (minus the return) without seed 777 episode 55
EV = os.path.join(ROOT, "results", "eval")
L = lambda n: -np.asarray(json.load(open(os.path.join(EV, n + ".json")))["per_episode"]["ret"], float)
T = {p: np.concatenate([L(f"c17_{g}_{p}") for g in ("main", "fresh", "confirm")]) for p in ("never", "dither", "spin", "recip")}
keep = np.ones(576, bool); keep[55] = False
k = math.ceil(0.1 * keep.sum())
cv = lambda x: np.sort(x, axis=-1)[..., -k:].mean(-1)
rng = np.random.default_rng(0)
idx = rng.integers(0, keep.sum(), (10000, keep.sum()))
tail = {}
for p in ("dither", "spin", "recip"):
    a, b = T["never"][keep], T[p][keep]
    r = cv(b[idx]) / cv(a[idx]) - 1
    tail[p] = dict(rel=float(100 * (cv(b) / cv(a) - 1)), lo=float(100 * np.percentile(r, 2.5)), hi=float(100 * np.percentile(r, 97.5)),
                   p_one=float((1 + np.sum(r >= 0)) / 10001))
    print("CVaR0.9 task without ep55", p, {a_: round(b_, 3) for a_, b_ in tail[p].items()})
out["cvar_task_wo55"] = tail
json.dump(out, open(os.path.join(ROOT, "results", "exp17_spectral_check.json"), "w"), indent=1)
