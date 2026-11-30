"""Paired statistics for the mechanism experiments (exp9 drag-only, exp9b frozen states).
Each in-dropout dither cell is compared with no in-dropout dither on the same 64 flights (same seed),
within geometry x filter x pre-dither. Writes results/exp9_summary.json."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from probe.stats import paired_summary, signflip_p

ROOT = os.path.join(os.path.dirname(__file__), "..")
out = {}
for fname in ["exp9_discriminate.json", "exp9b_frozen.json"]:
    path = os.path.join(ROOT, "results", fname)
    if not os.path.exists(path):
        continue
    res = json.load(open(path))
    keys = [k for k in res if not k.startswith("fit/")]
    for k in keys:
        g, f, pre, dur = k.split("/")
        if dur == "during0":
            continue
        ref = res[f"{g}/{f}/{pre}/during0"]["drift"]
        s = paired_summary(ref, res[k]["drift"])
        s["p"] = signflip_p(np.asarray(res[k]["drift"]) - np.asarray(ref))
        row = dict(src=fname, ref=float(np.mean(ref)), mean=s["mean"], rel=s["rel"], ci=list(s["ci"]), p=s["p"])
        if "werr_end" in res[k]:
            row.update(werr_start=float(np.mean(res[k]["werr_start"])), werr_end=float(np.mean(res[k]["werr_end"])),
                       werr_end_ref=float(np.mean(res[f"{g}/{f}/{pre}/during0"]["werr_end"])))
        out[f"{fname[:5]}:{k}"] = row
        print(f"{fname[:6]} {k:34s} {row['ref']:.3f} -> {row['mean']:.3f} m  {row['rel']:+6.1f} %  CI [{s['ci'][0]:+.3f},{s['ci'][1]:+.3f}]  p={s['p']:.4f}"
              + (f"  wind err end {row['werr_end_ref']:.3f}->{row['werr_end']:.3f}" if "werr_end" in row else ""))
json.dump(out, open(os.path.join(ROOT, "results", "exp9_summary.json"), "w"), indent=1)
