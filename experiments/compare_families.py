"""Same-flight comparison of this work with the principle of each related-work family (Table 'related'), as
implemented in Table 'methods', on the 192 held-out mixed-domain flights (seeds 777-778).
This work: position-state filter with the reciprocating full turn (c17_main_recip, which reproduced the exp11
never-probing and dither episodes exactly). Each family is flown with the better of its filters where both exist.
Effect: relative change of the mean settled drift (and path error) of this work against the family, with a 95 %
paired bootstrap interval of the ratio of means (10000 resamples, rng seed 0, as fig_pareto.py); learned policies
(five training seeds): two-level bootstrap over seeds and flights. p: two-sided sign-flip test on the per-flight
differences (seed-averaged for learned policies), Holm-adjusted over the family comparisons.
Writes results/compare_families.json and prints a summary."""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from probe.stats import signflip_p, holm

ROOT = os.path.join(os.path.dirname(__file__), "..")
EV = os.path.join(ROOT, "results", "eval")
OURS = "c17_main_recip"
FAM = [("passive drag-aided wind and bias filter", ["never"]),
       ("outage correction (position in the filter)", ["pos_never"]),
       ("open-loop active sensing (constant dither)", ["pos_always_A45"]),
       ("rotation modulation at all times", ["pos_always_A120"]),
       ("priced information (diagonal rule)", ["pos_analytic_lam30"]),
       ("constrained RL (SAC residual, variance-reduced)", ["agent_v2_s%d" % s for s in range(5)])]
KEYS = ("drift_settled", "path_rms", "yaw_dev_rms_deg")


def load(f):
    d = json.load(open(os.path.join(EV, f + ".json")))
    assert d["seeds"] == [777, 778] and d["n"] == 192, f
    return {k: np.asarray(d["per_episode"][k], float) for k in KEYS + ("seed",)}


if __name__ == "__main__":
    ours = load(OURS)
    out = dict(ours=OURS, ours_means={k: float(ours[k].mean()) for k in KEYS}, families=[])
    p_d, p_p = [], []
    for name, files in FAM:
        runs = [load(f) for f in files]
        for r in runs:
            assert np.array_equal(r["seed"], ours["seed"]), files
        fam = {k: np.stack([r[k] for r in runs]) for k in KEYS}   # (S, E)
        row = dict(family=name, files=files, means={k: float(fam[k].mean()) for k in KEYS})
        for k, tag in (("drift_settled", "drift"), ("path_rms", "path")):
            base = fam[k] if len(files) > 1 else fam[k][0]
            # effect of this work against the family: mean(ours)/mean(family) - 1, CI by resampling flights (and seeds)
            rng = np.random.default_rng(0)
            E = ours[k].shape[0]
            r = np.empty(10000)
            for i in range(10000):
                ei = rng.integers(0, E, E)
                if base.ndim == 1:
                    r[i] = ours[k][ei].mean() / base[ei].mean()
                else:
                    si = rng.integers(0, base.shape[0], base.shape[0])
                    r[i] = ours[k][ei].mean() / base[np.ix_(si, ei)].mean()
            lo, hi = np.percentile(100 * (r - 1), [2.5, 97.5])
            bm = base.mean(axis=0) if base.ndim == 2 else base
            row[tag] = dict(rel=float(100 * (ours[k].mean() / bm.mean() - 1)), lo=float(lo), hi=float(hi),
                            p=signflip_p(ours[k] - bm))
        p_d.append(row["drift"]["p"]); p_p.append(row["path"]["p"])
        out["families"].append(row)
    for row, a, b in zip(out["families"], holm(p_d), holm(p_p)):
        row["drift"]["p_holm"] = a; row["path"]["p_holm"] = b
    json.dump(out, open(os.path.join(ROOT, "results", "compare_families.json"), "w"), indent=1)
    m = out["ours_means"]
    print("ours %s: drift %.3f m, path %.3f m, heading %.1f deg" %
          (OURS, m["drift_settled"], m["path_rms"], m["yaw_dev_rms_deg"]))
    for row in out["families"]:
        mm, d, p = row["means"], row["drift"], row["path"]
        print("%-48s drift %.3f path %.3f head %5.1f | ours vs: drift %+.1f%% [%+.1f, %+.1f] pH=%.4f"
              " | path %+.1f%% [%+.1f, %+.1f] pH=%.4f" % (row["family"], mm["drift_settled"], mm["path_rms"],
              mm["yaw_dev_rms_deg"], d["rel"], d["lo"], d["hi"], d["p_holm"], p["rel"], p["lo"],
              p["hi"], p["p_holm"]))
