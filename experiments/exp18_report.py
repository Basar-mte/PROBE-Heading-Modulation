"""Analysis of the strengthening runs (exploratory): reproduction, robustness of the theory-derived carousels, the
leakage-free reciprocating turn, the flight-level oracle bound and the onboard cost. Writes results/exp18_summary.json and
results/tex/tab_robust_carousel.tex."""
import os, sys, json, math
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from probe.stats import holm
EV = os.path.join(ROOT, "results", "eval")
NB = 10000


def L(name, key="drift_settled"):
    d = json.load(open(os.path.join(EV, name + ".json")))["per_episode"]
    return -np.asarray(d["ret"], float) if key == "task" else np.asarray(d[key], float)


def flip_two(d, n=20000, seed=1):
    rng = np.random.default_rng(seed)
    null = np.abs((rng.choice([-1.0, 1.0], size=(n, len(d))) * d[None, :]).mean(1))
    return float((1 + np.sum(null >= abs(d.mean()) - 1e-15)) / (n + 1))


def comp(a, b, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (NB, len(a)))
    r = b[idx].mean(1) / a[idx].mean(1) - 1
    return dict(ref=float(a.mean()), val=float(b.mean()), rel=float(100 * (b.mean() / a.mean() - 1)),
                lo=float(100 * np.percentile(r, 2.5)), hi=float(100 * np.percentile(r, 97.5)), p=flip_two(b - a))


def cvar_comp(a, b, alpha=0.9, seed=0):
    rng = np.random.default_rng(seed)
    k = max(1, math.ceil((1 - alpha) * len(a) - 1e-9))
    cv = lambda X: np.sort(X, axis=-1)[..., -k:].mean(-1)
    idx = rng.integers(0, len(a), (NB, len(a)))
    r = cv(b[idx]) / cv(a[idx]) - 1
    return dict(rel=float(100 * (cv(b) / cv(a) - 1)), lo=float(100 * np.percentile(r, 2.5)), hi=float(100 * np.percentile(r, 97.5)))


if __name__ == "__main__":
    out = {}
    # ---- reproduction
    rep = {"c18_repro_recip vs c17_main_recip": float(np.max(np.abs(L("c18_repro_recip") - L("c17_main_recip"))))}
    for r in ("sig0.3", "sig0.8", "klo", "khi"):
        rep[f"rob {r} never"] = float(np.max(np.abs(L(f"c18_rob_{r}_never") - L(f"rob_{r}_pos_never"))))
        rep[f"rob {r} dither"] = float(np.max(np.abs(L(f"c18_rob_{r}_dither") - L(f"rob_{r}_pos_dropdither_sel"))))
    out["reproduction_max_abs_diff"] = rep
    print("reproduction:", rep)

    # ---- robustness of the carousels
    rob = {}
    for r in ("sig0.3", "sig0.8", "klo", "khi"):
        D = {p: L(f"c18_rob_{r}_{p}") for p in ("never", "dither", "spin", "recip", "recip_bal")}
        Y = {p: L(f"c18_rob_{r}_{p}", "yaw_dev_rms_deg") for p in D}
        rob[r] = {f"{p} vs never": comp(D["never"], D[p]) for p in ("dither", "spin", "recip", "recip_bal")}
        rob[r].update({f"{p} vs dither": comp(D["dither"], D[p]) for p in ("spin", "recip", "recip_bal")})
        rob[r]["means"] = {p: float(v.mean()) for p, v in D.items()}
        rob[r]["yaw"] = {p: float(v.mean()) for p, v in Y.items()}
    # Holm across the 12 'vs dither' comparisons of the theory-derived carousels
    keys = [(r, f"{p} vs dither") for r in rob for p in ("spin", "recip", "recip_bal")]
    for (r, k), a in zip(keys, holm([rob[r][k]["p"] for r, k in keys])):
        rob[r][k]["p_holm"] = a
    keys = [(r, f"{p} vs never") for r in rob for p in ("dither", "spin", "recip", "recip_bal")]
    for (r, k), a in zip(keys, holm([rob[r][k]["p"] for r, k in keys])):
        rob[r][k]["p_holm"] = a
    out["robustness"] = rob
    for r, v in rob.items():
        print(r, "  ".join(f"{k} {v[k]['rel']:+.0f}% (Holm {v[k]['p_holm']:.3f})" for k in v if "vs" in k))

    # ---- leakage-free reciprocating turn
    P = {p: np.concatenate([L(f"c17_{g}_{p}") for g in ("main", "fresh", "confirm")]) for p in ("never", "dither", "spin", "recip")}
    P["recip_bal"] = np.concatenate([L(f"c18_bal_{g}") for g in ("main", "fresh", "confirm")])
    T = {p: np.concatenate([L(f"c17_{g}_{p}", "task") for g in ("main", "fresh", "confirm")]) for p in ("never", "dither", "spin", "recip")}
    T["recip_bal"] = np.concatenate([L(f"c18_bal_{g}", "task") for g in ("main", "fresh", "confirm")])
    Y = {p: np.concatenate([L(f"c17_{g}_{p}", "yaw_dev_rms_deg") for g in ("main", "fresh", "confirm")]) for p in ("never", "dither", "spin", "recip")}
    Y["recip_bal"] = np.concatenate([L(f"c18_bal_{g}", "yaw_dev_rms_deg") for g in ("main", "fresh", "confirm")])
    bal = {"vs never": comp(P["never"], P["recip_bal"]), "vs dither": comp(P["dither"], P["recip_bal"]),
           "vs recip": comp(P["recip"], P["recip_bal"]), "vs spin": comp(P["spin"], P["recip_bal"]),
           "task vs recip": comp(T["recip"], T["recip_bal"]), "task vs never": comp(T["never"], T["recip_bal"]),
           "cvar drift vs never": cvar_comp(P["never"], P["recip_bal"]), "yaw": {p: float(v.mean()) for p, v in Y.items()},
           "means": {p: float(v.mean()) for p, v in P.items()}, "task means": {p: float(v.mean()) for p, v in T.items()},
           "task medians": {p: float(np.median(v)) for p, v in T.items()}}
    keep = np.ones(576, bool); keep[55] = False
    bal["wo55 task vs never"] = comp(T["never"][keep], T["recip_bal"][keep])
    bal["wo55 task recip vs never"] = comp(T["never"][keep], T["recip"][keep])
    bal["per set vs dither"] = {g: comp(L(f"c17_{g}_dither"), L(f"c18_bal_{g}")) for g in ("main", "fresh", "confirm")}
    sh = {p: L(f"c17_shore_{p}") for p in ("never", "dither", "recip")}
    bal["shore vs never"] = comp(sh["never"], L("c18_bal_shore"))
    bal["shore vs dither"] = comp(sh["dither"], L("c18_bal_shore"))
    out["balanced_recip"] = bal
    print("balanced:", {k: (round(v["rel"], 1), round(v.get("p", float("nan")), 4)) for k, v in bal.items() if isinstance(v, dict) and "rel" in v})
    print("  yaw", bal["yaw"], " task means", {k: round(v, 1) for k, v in bal["task means"].items()})

    # ---- oracle bound (optimistic: per-flight choice selects on outcome noise)
    orc = {}
    for p in ("dither", "spin", "recip"):
        o = np.minimum(P["never"], P[p]).mean()
        ot = np.minimum(T["never"], T[p]).mean()
        orc[p] = dict(drift=float(o), drift_rel_vs_policy=float(100 * (o / P[p].mean() - 1)), task=float(ot),
                      task_rel_vs_policy=float(100 * (ot / T[p].mean() - 1)))
    out["oracle_flight_level"] = orc
    out["feasibility"] = json.load(open(os.path.join(ROOT, "results", "exp18_feasibility.json")))
    json.dump(out, open(os.path.join(ROOT, "results", "exp18_summary.json"), "w"), indent=1)

    # ---- table: robustness of the carousels (change of settled drift against never probing)
    lab = {"sig0.3": r"$\sigma=\SI{0.3}{m/s^2}$", "sig0.8": r"$\sigma=\SI{0.8}{m/s^2}$", "klo": r"$k\in[0.12,0.18]\,\si{s^{-1}}$", "khi": r"$k\in[0.45,0.60]\,\si{s^{-1}}$"}
    f = lambda v: f"${v['rel']:+.0f}${'' if v['p_holm'] < 0.05 else '$^{\\text{n.s.}}$'}"
    rows = []
    for r in ("sig0.3", "sig0.8", "klo", "khi"):
        v = rob[r]
        rows.append(f"{lab[r]} & {v['means']['never']:.3f} & {f(v['dither vs never'])} & {f(v['spin vs never'])} & {f(v['recip vs never'])} & {f(v['recip_bal vs never'])}"
                    f" & {f(v['recip vs dither'])} & {f(v['recip_bal vs dither'])} \\\\")
    tex = r"""\begin{table*}[t]\centering
\caption{Robustness of the theory-derived carousels at the ends of the plausible ranges of the unmeasured constants (position-state filter, 192 paired held-out flights per setting, every parameter as at the nominal setting). Relative change (\%) of the mean settled drift; Holm-adjusted within each comparison family, $^{\text{n.s.}}$ not significant at 0.05. Exploratory, not pre-registered; never probing and the dither reproduced the earlier robustness runs exactly.}\label{tab:robustCarousel}
\footnotesize\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccccccc}\toprule
 & never (m) & \multicolumn{4}{c}{against never probing} & \multicolumn{2}{c}{against the dither} \\ \cmidrule(lr){3-6}\cmidrule(lr){7-8}
setting & & dither & spin & recip. & balanced recip. & recip. & balanced recip. \\ \midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    os.makedirs(os.path.join(ROOT, "results", "tex"), exist_ok=True)
    open(os.path.join(ROOT, "results", "tex", "tab_robust_carousel.tex"), "w", encoding="utf-8").write(tex)
    print("wrote results/exp18_summary.json and results/tex/tab_robust_carousel.tex")
