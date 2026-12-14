"""Report for exp22 (crossover at three yaw-rate caps) against the registered predictions.

Per cell: relative change of the mean settled drift, dither against hold, with a 95% paired percentile bootstrap
interval of the ratio of means (10000 resamples) and one-sided paired sign-flip permutation p-values (reduction and
increase). Evaluates H1-H4 of results/exp22_crossover_caps_prediction.json exactly as registered.
Writes results/exp22_summary.json.
"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from probe.stats import holm

ROOT = os.path.join(os.path.dirname(__file__), "..")


def one_sided(d, n_perm=20000, seed=1):
    """One-sided sign-flip p for mean(d) < 0 (reduction)."""
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = (signs * d[None, :]).mean(axis=1)
    return float((1 + np.sum(null <= d.mean() + 1e-15)) / (n_perm + 1))


def ratio_ci(a, b, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    r = b[idx].mean(1) / a[idx].mean(1) - 1
    return 100 * np.percentile(r, 2.5), 100 * np.percentile(r, 97.5)


if __name__ == "__main__":
    R = json.load(open(os.path.join(ROOT, "results", "exp22_crossover_caps.json")))
    P = json.load(open(os.path.join(ROOT, "results", "exp22_crossover_caps_prediction.json")))
    rows = {}
    for c in R["caps"]:
        for m in R["mults"]:
            a = np.array(R["cells"][f"{c}|{m}|False"]["settled"]); b = np.array(R["cells"][f"{c}|{m}|True"]["settled"])
            d = b - a
            lo, hi = ratio_ci(a, b)
            rows[f"{c}|{m}"] = dict(cap=c, mult=m, period=R["cells"][f"{c}|{m}|True"]["period"],
                                    T_mean=float(np.mean(R["cells"][f"{c}|{m}|True"]["T"])),
                                    hold=float(a.mean()), dither=float(b.mean()), rel=float(100 * (b.mean() / a.mean() - 1)),
                                    lo=float(lo), hi=float(hi), p_red=one_sided(d), p_inc=one_sided(-d),
                                    pred=P["cells"][f"{c}|{m}"]["pred_rel"])
    # H1: reduction at 2 and 3 periods, Holm over six cells
    k1 = [f"{c}|{m}" for c in R["caps"] for m in (2.0, 3.0)]
    adj = holm([rows[k]["p_red"] for k in k1])
    for k, q in zip(k1, adj):
        rows[k]["p_red_holm"] = q
    H1 = all(q < 0.05 for q in adj)
    # H2: no significant reduction at 0.75 and 1 (unadjusted one-sided p > 0.05), and rel > 0 at 0.75
    k2 = [f"{c}|{m}" for c in R["caps"] for m in (0.75, 1.0)]
    H2a = all(rows[k]["p_red"] > 0.05 for k in k2)
    H2b = all(rows[f"{c}|0.75"]["rel"] > 0 for c in R["caps"])
    # H3: sign switches between 1 and 2 periods in each cap (point estimates: >= 0 at 1 period, < 0 at 1.5 and 2)
    H3 = {str(c): dict(at1=rows[f"{c}|1.0"]["rel"], at15=rows[f"{c}|1.5"]["rel"], at2=rows[f"{c}|2.0"]["rel"],
                       holds=bool(rows[f"{c}|1.0"]["rel"] >= 0 and rows[f"{c}|2.0"]["rel"] < 0)) for c in R["caps"]}
    # H4: prediction inside the 95% interval in >= 12 of 15 cells
    inside = {k: bool(r["lo"] <= r["pred"] <= r["hi"]) for k, r in rows.items()}
    H4 = sum(inside.values()) >= 12
    out = dict(rows=rows, H1=dict(supported=H1, holm=dict(zip(k1, adj))), H2=dict(no_reduction=H2a, raised_at_075=H2b,
               supported=bool(H2a and H2b)), H3=H3, H4=dict(inside=inside, n_inside=int(sum(inside.values())), supported=H4))
    json.dump(out, open(os.path.join(ROOT, "results", "exp22_summary.json"), "w"), indent=1)
    for k, r in rows.items():
        print(f"cap {r['cap']:.0f} {r['mult']:4.2f} P ({r['T_mean']:5.2f} s): {r['rel']:+6.1f} % [{r['lo']:+6.1f}, {r['hi']:+6.1f}]  "
              f"p_red {r['p_red']:.4f} p_inc {r['p_inc']:.4f}  predicted {r['pred']:+6.1f} %  inside {inside[k]}")
    print("H1", H1, [round(q, 4) for q in adj]); print("H2", H2a, H2b); print("H3", {c: v["holds"] for c, v in H3.items()})
    print("H4", out["H4"]["n_inside"], "of 15")
