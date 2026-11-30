"""Cross-backend agreement of the policy comparison (numpy vs MuJoCo, same 96 paired episodes).
Writes results/exp6_backends.json."""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from probe.stats import paired_summary
EV = os.path.join(os.path.dirname(__file__), "..", "results", "eval")
ld = lambda n: np.asarray(json.load(open(os.path.join(EV, n + ".json")))["per_episode"]["drift_total"])
out = {}
for pol in ["never", "always_A45", "analytic_lam30"]:
    a, b = ld(f"np48_{pol}"), ld(f"mj_{pol}")
    out[pol] = dict(np_mean=float(a.mean()), mj_mean=float(b.mean()), corr=float(np.corrcoef(a, b)[0, 1]),
                    backend_diff=paired_summary(a, b))
    print(f"{pol:15s} numpy {a.mean():.3f}  MuJoCo {b.mean():.3f}  per-episode r={out[pol]['corr']:.3f}  "
          f"MuJoCo-numpy {out[pol]['backend_diff']['diff']:+.3f} [{out[pol]['backend_diff']['ci'][0]:+.3f},{out[pol]['backend_diff']['ci'][1]:+.3f}]")
for be, pre in [("numpy", "np48"), ("mujoco", "mj")]:
    for pol in ["always_A45", "analytic_lam30"]:
        s = paired_summary(ld(f"{pre}_never"), ld(f"{pre}_{pol}"))
        out[f"{be}/{pol}_vs_never"] = s
        print(f"{be:7s} {pol:15s} vs never: {s['diff']:+.3f} [{s['ci'][0]:+.3f},{s['ci'][1]:+.3f}] ({s['rel']:+.1f} %) p={s['p_perm']:.4f}")
json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "results", "exp6_backends.json"), "w"), indent=1)
