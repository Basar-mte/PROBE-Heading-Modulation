"""Held-out evaluation of recoverability-gated carouselling (results/recover/eval, 192 paired episodes).
Relative changes use ratio-of-means bootstrap intervals; p values are paired sign-flip tests, Holm-corrected
within each family. Writes results/recover/summary.json."""
import os, sys, json
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from probe.stats import signflip_p, holm

SUB = sys.argv[1] if len(sys.argv) > 1 else "eval2"
D = os.path.join(ROOT, "results", "recover", SUB)
R = {f[:-5]: json.load(open(os.path.join(D, f)))["per_episode"] for f in sorted(os.listdir(D))}
LAB = dict(base_never="current filter, never probe", base_dropdither="current filter, dropout dither 120 (paper's best)",
           pos_never="position filter, never probe", pos_dropdither120="position filter, dropout dither 120",
           pos_dropdither="position filter, dropout dither (re-selected A)",
           pos_rgs="position filter, recoverability-gated carousel (NEW)", pos_tgs="position filter, time-gated (ablation)")


def ratio_ci(a, b, B=10000):
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(a), (B, len(a)))
    r = b[idx].mean(1) / a[idx].mean(1) - 1
    return 100 * (b.mean() / a.mean() - 1), 100 * np.percentile(r, 2.5), 100 * np.percentile(r, 97.5)


def cmp(ref, pol, key):
    a, b = np.asarray(R[ref][key], float), np.asarray(R[pol][key], float)
    rel, lo, hi = ratio_ci(a, b)
    return dict(ref=ref, pol=pol, key=key, rel=rel, lo=lo, hi=hi, p=float(signflip_p(b - a)))


if "base_never" in R and SUB == "eval":
    st = json.load(open(os.path.join(ROOT, "results", "eval", "never.json")))["per_episode"]["drift_total"]
    print("pairing check vs results/eval/never.json: max |diff| =", float(np.abs(np.asarray(R["base_never"]["drift_total"]) - st).max()))

print(f"\n{'policy':52s} {'settled':>8s} {'@reacq':>7s} {'path':>6s} {'heading':>8s} {'return':>8s}")
for k in LAB:
    if k in R:
        v = R[k]
        print(f"{LAB[k]:52s} {np.mean(v['drift_settled']):8.3f} {np.mean(v['drift_total']):7.3f} {np.mean(v['path_rms']):6.3f}"
              f" {np.mean(v['yaw_dev_rms_deg']):7.1f}° {np.mean(v['ret']):8.2f}")

FAMS = {
    "primary (new rule)": [("base_dropdither", "pos_rgs"), ("pos_dropdither", "pos_rgs"), ("pos_dropdither120", "pos_rgs"),
                           ("pos_never", "pos_rgs")],
    "ablation": [("pos_tgs", "pos_rgs")],
    "position filter (reviewer check)": [("base_never", "pos_never"), ("pos_never", "pos_dropdither120"),
                                         ("pos_never", "pos_dropdither"), ("base_dropdither", "pos_dropdither120")],
}
summary = {}
for key in ["drift_settled", "drift_total", "path_rms", "yaw_dev_rms_deg", "ret"]:
    print(f"\n==== {key}")
    for fam, pairs in FAMS.items():
        rows = [cmp(a, b, key) for a, b in pairs if a in R and b in R]
        for r, ph in zip(rows, holm([r["p"] for r in rows])):
            r["p_holm"] = float(ph)
            print(f"  [{fam}] {r['pol']:15s} vs {r['ref']:15s} {r['rel']:+6.1f}% [{r['lo']:+6.1f}, {r['hi']:+6.1f}]  Holm p={r['p_holm']:.4f}")
        summary.setdefault(key, {})[fam] = rows
json.dump(summary, open(os.path.join(ROOT, "results", "recover", f"summary_{SUB}.json"), "w"), indent=1)

# where the benefit comes from: drift by total dropout time per flight
if "base_never" in R:
    dt = np.asarray(R["base_never"]["drop_time"])
    keys = [k for k in LAB if k in R]
    print(f"\nsettled drift by total dropout time per flight\n{'s':>9s} {'n':>4s} " + " ".join(f"{k[:14]:>14s}" for k in keys))
    for lo, hi in [(0.01, 3), (3, 6), (6, 10), (10, 100)]:
        m = (dt >= lo) & (dt < hi)
        print(f"{lo:>4}-{hi:<4} {m.sum():4d} " + " ".join(f"{np.mean(np.asarray(R[k]['drift_settled'])[m]):14.3f}" for k in keys))
