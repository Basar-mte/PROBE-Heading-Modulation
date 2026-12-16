"""Analysis of the pre-registered optimal-carousel experiment (results/prereg_carousel.md), exactly as registered.

R0 reproduction; corridor family C1-C3 (Holm over six tests) and C4; mixed-domain family M1-M3 (Holm over three) and
M4; price/tail family P1 (spin, recip), P3 (Holm over three) and P2; S1 (two comparisons, Holm); L1.
Writes results/exp17_summary.json and results/tex/tab_carousel.tex.
"""
import os, sys, json, math
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from probe.stats import holm

EV = os.path.join(ROOT, "results", "eval")
NB = 10000


def load(name, key="drift_settled"):
    if key == "task":   # task cost of the paper: minus the return (price of looking plus path error)
        return -np.asarray(json.load(open(os.path.join(EV, name + ".json")))["per_episode"]["ret"], float)
    return np.asarray(json.load(open(os.path.join(EV, name + ".json")))["per_episode"][key], float)


def flip_one(d, n=20000, seed=1):
    """One-sided sign-flip p for mean(d) < 0."""
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    obs = d.mean()
    null = (rng.choice([-1.0, 1.0], size=(n, len(d))) * d[None, :]).mean(1)
    return float((1 + np.sum(null <= obs + 1e-15)) / (n + 1))


def flip_two(d, n=20000, seed=1):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    null = np.abs((rng.choice([-1.0, 1.0], size=(n, len(d))) * d[None, :]).mean(1))
    return float((1 + np.sum(null >= abs(d.mean()) - 1e-15)) / (n + 1))


def ratio_ci(a, b, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (NB, len(a)))
    r = b[idx].mean(1) / a[idx].mean(1) - 1
    return 100 * (b.mean() / a.mean() - 1), 100 * np.percentile(r, 2.5), 100 * np.percentile(r, 97.5)


def compare(a, b, one_sided=True):
    rel, lo, hi = ratio_ci(a, b)
    d = b - a
    return dict(ref=float(a.mean()), val=float(b.mean()), rel=float(rel), lo=float(lo), hi=float(hi),
                p=flip_one(d) if one_sided else flip_two(d))


def cvar(x, alpha=0.9):
    k = max(1, math.ceil((1 - alpha) * len(x) - 1e-9))
    return float(np.sort(x)[-k:].mean())


def test_cvar(a, b, alpha=0.9, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (NB, len(a)))
    k = max(1, math.ceil((1 - alpha) * len(a) - 1e-9))
    ca = np.sort(a[idx], axis=1)[:, -k:].mean(1)
    cb = np.sort(b[idx], axis=1)[:, -k:].mean(1)
    r = cb / ca - 1
    return dict(ref=cvar(a, alpha), val=cvar(b, alpha), rel=float(100 * (cvar(b, alpha) / cvar(a, alpha) - 1)),
                lo=float(100 * np.percentile(r, 2.5)), hi=float(100 * np.percentile(r, 97.5)), p=float((1 + np.sum(r >= 0)) / (1 + NB)))


def pooled(pol, key="drift_settled"):
    return np.concatenate([load(f"c17_{g}_{pol}", key) for g in ("main", "fresh", "confirm")])


if __name__ == "__main__":
    out = {}
    # ---------------- R0 reproduction
    r0 = {}
    for new, old in [("c17_main_never", "pos_never"), ("c17_main_dither", "pos_dropdither_sel"),
                     ("c17_confirm_never", "cf_pos_never"), ("c17_confirm_dither", "cf_pos_dropdither_sel")]:
        a, b = load(new), load(old)
        r0[new] = dict(old=old, max_abs_diff=float(np.max(np.abs(a - b))), n=len(a))
    cor = json.load(open(os.path.join(ROOT, "results", "exp17_corridor.json")))["cells"]
    ex13 = json.load(open(os.path.join(ROOT, "results", "exp13_recover_mechanism.json")))["cells"]
    for rad in (1.0, 2.0, 3.0, 4.5):
        for pol, d in (("hold", "False"), ("dither", "True")):
            a = np.array(cor[f"{rad}|{pol}|0.0"]["settled"]); b = np.array(ex13[f"{rad}|ukf_pos|{d}|True"]["settled"])
            r0[f"corridor_{rad}_{pol}"] = dict(max_abs_diff=float(np.max(np.abs(a - b))), n=len(a))
    out["R0"] = r0
    print("R0 reproduction (max |diff| per flight):", {k: v["max_abs_diff"] for k, v in r0.items()})

    # ---------------- corridor family
    S = lambda rad, pol, sc="0.0", key="settled": np.array(cor[f"{rad}|{pol}|{sc}"][key])
    cfam, cnames = [], []
    for rad, T in ((3.0, "5.8"), (4.5, "8.5")):
        cfam.append(compare(S(rad, "hold"), S(rad, "spin"))); cnames.append(f"C1 spin<hold {T}s")
    for rad, T in ((3.0, "5.8"), (4.5, "8.5")):
        cfam.append(compare(S(rad, "dither"), S(rad, "spin"))); cnames.append(f"C2 spin<dither {T}s")
    for rad, T in ((3.0, "5.8"), (4.5, "8.5")):
        cfam.append(compare(S(rad, "dither"), S(rad, "recip"))); cnames.append(f"C3 recip<dither {T}s")
    adj = holm([c["p"] for c in cfam])
    for c, a in zip(cfam, adj):
        c["p_holm"] = a
    out["corridor"] = dict(zip(cnames, cfam))
    desc = {}
    for rad in (1.0, 2.0, 3.0, 4.5):
        T = float(np.mean(S(rad, "hold", key="drop_s")))
        desc[f"{T:.1f}"] = {pol: compare(S(rad, "hold"), S(rad, pol), one_sided=False) for pol in ("dither", "spin", "recip")}
        desc[f"{T:.1f}"]["hold_mean"] = float(S(rad, "hold").mean())
        desc[f"{T:.1f}"]["yaw_rms"] = {pol: float(np.mean(S(rad, pol, key="yaw_rms_drop_deg"))) for pol in ("hold", "dither", "spin", "recip")}
    out["corridor_desc"] = desc
    # C4: rise of the end-of-flight error with the 0.5 % scale factor, spin against recip and dither
    rise = {pol: S(3.0, pol, "0.005", "end_err") - S(3.0, pol, "0.0", "end_err") for pol in ("hold", "dither", "spin", "recip")}
    c4 = {}
    for other in ("recip", "dither"):
        d = rise[other] - rise["spin"]                # < 0 if the spin rises more
        c4[f"spin rises more than {other}"] = dict(rise_spin=float(rise["spin"].mean()), rise_other=float(rise[other].mean()), p=flip_one(d))
    c4["rise_mean"] = {k: float(v.mean()) for k, v in rise.items()}
    c4["end_err_scale"] = {pol: float(S(3.0, pol, "0.005", "end_err").mean()) for pol in ("hold", "dither", "spin", "recip")}
    c4["end_err_noscale"] = {pol: float(S(3.0, pol, "0.0", "end_err").mean()) for pol in ("hold", "dither", "spin", "recip")}
    out["C4"] = c4
    for k, v in out["corridor"].items():
        print(f"  {k:22s} {v['ref']:.3f} -> {v['val']:.3f}  {v['rel']:+.1f}% [{v['lo']:+.0f},{v['hi']:+.0f}]  p={v['p']:.4f}  Holm {v['p_holm']:.4f}")
    print("  C4:", json.dumps(c4))

    # ---------------- mixed domain, pooled 576
    P = {pol: pooled(pol) for pol in ("never", "dither", "spin", "recip")}
    mfam = [compare(P["never"], P["spin"]), compare(P["dither"], P["spin"]), compare(P["never"], P["recip"])]
    mn = ["M1 spin<never", "M2 spin<dither", "M3 recip<never"]
    for c, a in zip(mfam, holm([c["p"] for c in mfam])):
        c["p_holm"] = a
    out["mixed"] = dict(zip(mn, mfam))
    out["mixed"]["M4 recip vs dither"] = compare(P["dither"], P["recip"], one_sided=False)
    rep = {}
    for g in ("main", "fresh", "confirm"):
        L = {pol: load(f"c17_{g}_{pol}") for pol in ("never", "dither", "spin", "recip")}
        rep[g] = {"spin<never": compare(L["never"], L["spin"]), "spin<dither": compare(L["dither"], L["spin"]),
                  "recip<never": compare(L["never"], L["recip"]), "recip vs dither": compare(L["dither"], L["recip"], one_sided=False),
                  "means": {k: float(v.mean()) for k, v in L.items()}}
    out["mixed_replication"] = rep
    # exploratory: without the flight that starts inside a dropout (seed 777 episode 55)
    keep = np.ones(576, bool); keep[55] = False
    out["mixed_wo55"] = {"spin<never": compare(P["never"][keep], P["spin"][keep]), "spin<dither": compare(P["dither"][keep], P["spin"][keep]),
                         "recip<never": compare(P["never"][keep], P["recip"][keep]), "recip vs dither": compare(P["dither"][keep], P["recip"][keep], one_sided=False)}
    for k, v in list(out["mixed"].items()):
        print(f"  {k:22s} {v['ref']:.3f} -> {v['val']:.3f}  {v['rel']:+.1f}% [{v['lo']:+.0f},{v['hi']:+.0f}]  p={v['p']:.4f}  Holm {v.get('p_holm', float('nan')):.4f}")
    for g, r in rep.items():
        print(f"  {g}: " + "  ".join(f"{k} {v['rel']:+.1f}% p={v['p']:.3f}" for k, v in r.items() if k != "means"))

    # ---------------- price and tail, pooled
    Y = {pol: pooled(pol, "yaw_dev_rms_deg") for pol in ("never", "dither", "spin", "recip")}
    C = {pol: pooled(pol, "task") for pol in ("never", "dither", "spin", "recip")}
    p1s = dict(dither=float(Y["dither"].mean()), val=float(Y["spin"].mean()), p=flip_one(Y["dither"] - Y["spin"]))
    p1r = dict(dither=float(Y["dither"].mean()), val=float(Y["recip"].mean()), p=flip_one(Y["dither"] - Y["recip"]))
    p3 = test_cvar(C["never"], C["spin"])
    ad = holm([p1s["p"], p1r["p"], p3["p"]])
    p1s["p_holm"], p1r["p_holm"], p3["p_holm"] = ad
    out["price"] = {"P1 spin yaw > dither": p1s, "P1 recip yaw > dither": p1r, "P3 CVaR task spin<never": p3,
                    "P2 task spin vs never": compare(C["never"], C["spin"], one_sided=False),
                    "task means": {k: float(v.mean()) for k, v in C.items()}, "task medians": {k: float(np.median(v)) for k, v in C.items()},
                    "yaw means": {k: float(v.mean()) for k, v in Y.items()},
                    "CVaR task": {pol: test_cvar(C["never"], C[pol]) for pol in ("dither", "spin", "recip")},
                    "CVaR drift": {pol: test_cvar(P["never"], P[pol]) for pol in ("dither", "spin", "recip")},
                    "task recip vs never": compare(C["never"], C["recip"], one_sided=False),
                    "task dither vs never": compare(C["never"], C["dither"], one_sided=False)}
    print("  price:", json.dumps({k: v for k, v in out["price"].items() if k.startswith("P")}, default=float))

    # ---------------- S1 gyro scale factor (group scale vs main, same flights)
    path = {pol: (load(f"c17_scale_{pol}", "path_rms"), load(f"c17_main_{pol}", "path_rms")) for pol in ("never", "dither", "spin", "recip")}
    rs = {pol: s - m for pol, (s, m) in path.items()}
    s1 = {f"spin rises more than {o}": dict(rise_spin=float(rs["spin"].mean()), rise_other=float(rs[o].mean()), p=flip_one(rs[o] - rs["spin"]))
          for o in ("dither", "recip")}
    for (k, v), a in zip(list(s1.items()), holm([v["p"] for v in s1.values()])):
        v["p_holm"] = a
    s1["path_scale"] = {pol: float(path[pol][0].mean()) for pol in path}
    s1["path_main"] = {pol: float(path[pol][1].mean()) for pol in path}
    s1["settled_scale"] = {pol: float(load(f"c17_scale_{pol}").mean()) for pol in path}
    s1["settled_scale_vs_never"] = {pol: compare(load("c17_scale_never"), load(f"c17_scale_{pol}"), one_sided=False) for pol in ("dither", "spin", "recip")}
    s1["task_scale"] = {pol: float(load(f"c17_scale_{pol}", "task").mean()) for pol in path}
    out["S1"] = s1
    print("  S1:", json.dumps({k: v for k, v in s1.items()}, default=float)[:900])

    # ---------------- L1 shoreline
    sh = {pol: load(f"c17_shore_{pol}") for pol in ("never", "dither", "spin", "recip")}
    out["L1"] = {"spin<dither": compare(sh["dither"], sh["spin"]), "spin<never": compare(sh["never"], sh["spin"], one_sided=False),
                 "recip<never": compare(sh["never"], sh["recip"], one_sided=False), "dither<never": compare(sh["never"], sh["dither"], one_sided=False),
                 "recip vs dither": compare(sh["dither"], sh["recip"], one_sided=False),
                 "task": {pol: float(load(f"c17_shore_{pol}", "task").mean()) for pol in sh},
                 "yaw": {pol: float(load(f"c17_shore_{pol}", "yaw_dev_rms_deg").mean()) for pol in sh}}
    print("  L1:", json.dumps(out["L1"], default=float)[:900])
    json.dump(out, open(os.path.join(ROOT, "results", "exp17_summary.json"), "w"), indent=1, default=float)
    print("wrote results/exp17_summary.json")
