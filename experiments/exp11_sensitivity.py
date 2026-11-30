"""Sensitivity checks for the position-state comparison (exp11) and the fresh-seed replication.

(a) Seeds 777-778: the probing-vs-never family under the position-state filter, recomputed without the flights in which
    never probing diverges (settled drift > 5 m; one flight that starts inside an 18.7 s dropout before the filter
    has converged). The excluded flights are listed; the full-sample result stays the primary one.
(b) Fresh seeds 779-780 (results/recover/eval2, selection done on training seeds 9000-9001): the same comparisons.

Writes results/exp11_sensitivity.json."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from probe.stats import signflip_p, holm

ROOT = os.path.join(os.path.dirname(__file__), "..")
NB = 10000


def per_ep(path, key):
    d = json.load(open(path))
    v = np.asarray(d["per_episode"][key], float)
    return -v if key == "ret" else v


def rel_ci(a, b, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (NB, len(a)))
    r = b[idx].mean(1) / a[idx].mean(1) - 1.0
    return 100 * (b.mean() / a.mean() - 1), 100 * np.percentile(r, 2.5), 100 * np.percentile(r, 97.5)


def family(ref, pols, key, mask=None):
    a = ref[key] if mask is None else ref[key][mask]
    rows = []
    for name, d in pols.items():
        b = d[key] if mask is None else d[key][mask]
        rel, lo, hi = rel_ci(a, b)
        rows.append(dict(pol=name, ref_mean=float(a.mean()), mean=float(b.mean()), rel=float(rel), lo=float(lo), hi=float(hi),
                         p=float(signflip_p(b - a))))
    for r, ph in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = float(ph)
    return rows


KEYS = ["drift_settled", "path_rms", "ret"]
out = {}

# (a) main held-out seeds, with and without the diverging flights
EV = os.path.join(ROOT, "results", "eval")
POS = ["pos_always_A120", "pos_refaware_tuned", "pos_dropdither_A120", "pos_dropdither_sel", "pos_tworole_tuned", "pos_gatedT", "pos_gatedU"]
load = lambda n: {k: per_ep(os.path.join(EV, n + ".json"), k) for k in KEYS}
ref = load("pos_never")
pols = {n: load(n) for n in POS}
bad = np.where(ref["drift_settled"] > 5.0)[0]
seeds = json.load(open(os.path.join(EV, "pos_never.json")))["per_episode"].get("seed")
out["excluded"] = [dict(index=int(i), seed=(int(seeds[i]) if seeds is not None else None),
                        never_drift=float(ref["drift_settled"][i]),
                        probing_drift={n: float(pols[n]["drift_settled"][i]) for n in POS}) for i in bad]
mask = np.ones(len(ref["drift_settled"]), bool); mask[bad] = False
out["main_all"] = {k: family(ref, pols, k) for k in KEYS}
out["main_excl"] = {k: family(ref, pols, k, mask) for k in KEYS}

# (b) fresh seeds 779-780
E2 = os.path.join(ROOT, "results", "recover", "eval2")
load2 = lambda n: {k: per_ep(os.path.join(E2, n + ".json"), k) for k in KEYS}
ref2 = load2("pos_never")
FRESH = {"pos_dropdither": "dropout dither, re-selected", "pos_dropdither120": "dropout dither 120", "pos_tgs": "time-gated",
         "pos_rgs": "recoverability-gated"}
pols2 = {n: load2(n) for n in FRESH}
out["fresh"] = {k: family(ref2, pols2, k) for k in KEYS}
out["fresh_filter"] = {k: family(load2("base_never"), {"pos_never": ref2}, k) for k in KEYS}
out["fresh_max_never_drift"] = float(ref2["drift_settled"].max())

json.dump(out, open(os.path.join(ROOT, "results", "exp11_sensitivity.json"), "w"), indent=1)
print("excluded:", out["excluded"])
for blk in ["main_all", "main_excl", "fresh", "fresh_filter"]:
    print("\n==", blk)
    for k in KEYS:
        for r in out[blk][k]:
            print(f"  {k:14s} {r['pol']:22s} {r['ref_mean']:8.3f} -> {r['mean']:8.3f}  {r['rel']:+6.1f}% [{r['lo']:+5.0f},{r['hi']:+5.0f}]  Holm p={r['p_holm']:.4f}")
print("fresh max never drift:", out["fresh_max_never_drift"])


# (c) descriptive: the typical flight against the tail. Share of flights in which a carousel lowers the task cost, and the
#     median paired change, under the position-state filter (added after the means were seen; descriptive only).
def typical(ref_path, pol_path):
    a, b = per_ep(ref_path, "ret"), per_ep(pol_path, "ret")
    da, db = per_ep(ref_path, "drift_settled"), per_ep(pol_path, "drift_settled")
    return dict(share_cost_lower=float(np.mean(b < a)), median_cost_change=float(np.median(b - a)),
                median_cost_ref=float(np.median(a)), median_cost_pol=float(np.median(b)),
                share_drift_lower=float(np.mean(db < da)), p90_drift_ref=float(np.percentile(da, 90)),
                p90_drift_pol=float(np.percentile(db, 90)), max_drift_ref=float(da.max()), max_drift_pol=float(db.max()))


out["typical"] = {}
sets = {"mixed": ("pos_never", {"dither": "pos_dropdither_sel", "dither120": "pos_dropdither_A120", "tworole": "pos_tworole_tuned", "gatedT": "pos_gatedT"})}
for e in ["lab", "warehouse", "forest", "urban", "shoreline"]:
    sets[e] = (f"env_{e}_pos_never", {"dither120": f"env_{e}_pos_dropdither", "tworole": f"env_{e}_pos_tworole", "gatedT": f"env_{e}_pos_gatedT"})
for s, (r, ps_) in sets.items():
    out["typical"][s] = {k: typical(os.path.join(EV, r + ".json"), os.path.join(EV, v + ".json")) for k, v in ps_.items()}
out["typical"]["fresh"] = {k: typical(os.path.join(E2, "pos_never.json"), os.path.join(E2, k + ".json")) for k in ["pos_dropdither", "pos_dropdither120", "pos_tgs"]}
json.dump(out, open(os.path.join(ROOT, "results", "exp11_sensitivity.json"), "w"), indent=1)
print("\n== typical flight (position-state filter)")
for s, v in out["typical"].items():
    for k, t in v.items():
        print(f"  {s:10s} {k:18s} cost lower in {100*t['share_cost_lower']:4.0f}% of flights, median cost {t['median_cost_ref']:6.1f} -> {t['median_cost_pol']:6.1f} | "
              f"drift lower in {100*t['share_drift_lower']:4.0f}%, p90 {t['p90_drift_ref']:5.2f} -> {t['p90_drift_pol']:5.2f}, max {t['max_drift_ref']:5.1f} -> {t['max_drift_pol']:5.1f}")
