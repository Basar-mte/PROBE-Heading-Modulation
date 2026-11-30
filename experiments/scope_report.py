"""Paired summary of results/scope_newidea/*.json (ratio-of-means bootstrap intervals, 96 paired episodes)."""
import os, sys, json, glob
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
D = os.path.join(ROOT, "results", sys.argv[1] if len(sys.argv) > 1 else "scope_newidea")
R = {os.path.basename(f)[:-5]: json.load(open(f))["per_episode"] for f in sorted(glob.glob(os.path.join(D, "*.json")))}


def rel(a, b, B=4000):
    """Relative change of mean(b) against mean(a), paired bootstrap 95% interval and sign-flip p."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(a), (B, len(a)))
    r = b[idx].mean(1) / a[idx].mean(1) - 1
    d = b - a
    s = rng.choice([-1, 1], (B, len(d)))
    p = (np.abs((s * d).mean(1)) >= abs(d.mean())).mean()
    return 100 * (b.mean() / a.mean() - 1), 100 * np.percentile(r, 2.5), 100 * np.percentile(r, 97.5), p


never = json.load(open(os.path.join(ROOT, "results", "eval", "never.json")))["per_episode"]
if "base_never" in R:
    d = np.abs(np.asarray(R["base_never"]["drift_total"]) - np.asarray(never["drift_total"][:96])).max()
    print(f"pairing check: base_never vs stored never.json (first 96): max |diff| = {d:.4f} m")

print(f"\n{'variant':24s} {'drift@reacq':>11s} {'drift settled':>13s} {'path RMS':>9s} {'yaw RMS':>8s} {'n_drop':>6s}")
for k, v in R.items():
    print(f"{k:24s} {np.mean(v['drift_total']):11.3f} {np.mean(v['drift_settled']):13.3f} {np.mean(v['path_rms']):9.3f}"
          f" {np.mean(v['yaw_dev_rms_deg']):8.1f} {np.mean(v['n_drop']):6.2f}")

refs = [r for r in ["base_never", "base_dropdither", "pos_never"] if r in R]
for metric in ["drift_settled", "drift_total", "path_rms"]:
    print(f"\n== {metric}: relative change (%) [95% CI] p")
    for ref in refs:
        for k, v in R.items():
            if k == ref:
                continue
            m, lo, hi, p = rel(R[ref][metric], v[metric])
            print(f"  {k:24s} vs {ref:16s} {m:+6.1f} [{lo:+6.1f},{hi:+6.1f}] p={p:.3f}")
