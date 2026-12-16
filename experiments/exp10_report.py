"""Statistics, tables and figures for the component ablations, the continuous-carouselling baseline and the
robustness sweep (experiments/exp10_ablations.py), plus the main-metrics comparison figure.

Writes results/tex/tab_ablation.tex, results/tex/tab_robust.tex, results/exp10_summary.json,
figures/main_metrics.{pdf,png} and figures/ablation.{pdf,png}.
Protocol as in Section stats of the manuscript: paired per episode, percentile bootstrap (10 000), sign-flip
permutation test, Holm within each family; relative changes use a paired bootstrap of the ratio of means."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from probe import plotstyle as ps
from probe.stats import signflip_p, holm, mde

ROOT = os.path.join(os.path.dirname(__file__), "..")
EV = os.path.join(ROOT, "results", "eval")
FIG = os.path.join(ROOT, "figures")
PAPER = os.path.join(ROOT, "results", "tex")  # generated LaTeX fragments
os.makedirs(PAPER, exist_ok=True)
NB = 10000
CODES = set()


def load(name):
    p = os.path.join(EV, name + ".json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    CODES.add(d.get("code"))
    return d


def ep(name, key="drift_total"):
    d = load(name)
    return None if d is None else np.asarray(d["per_episode"][key], float)


def seeds(prefix, key="drift_total", S=5):
    rows = [ep(f"{prefix}_s{s}", key) for s in range(S)]
    rows = [r for r in rows if r is not None]
    return None if not rows else np.stack([r[:min(len(x) for x in rows)] for r in rows])


def ratio_ci(a, b, seed=0):
    """Paired relative change mean(b)/mean(a) - 1 (in %), with a bootstrap CI over episodes."""
    rng = np.random.default_rng(seed)
    n = min(len(a), len(b)); a, b = a[:n], b[:n]
    idx = rng.integers(0, n, (NB, n))
    r = b[idx].mean(1) / a[idx].mean(1) - 1.0
    return 100 * (b.mean() / a.mean() - 1), 100 * np.percentile(r, 2.5), 100 * np.percentile(r, 97.5)


def compare(ref, pol, key="drift_total"):
    a, b = ep(ref, key), ep(pol, key)
    if a is None or b is None:
        return None
    n = min(len(a), len(b)); a, b = a[:n], b[:n]
    d = b - a
    rel, lo, hi = ratio_ci(a, b)
    return dict(ref=ref, pol=pol, n=int(n), ref_mean=float(a.mean()), mean=float(b.mean()), diff=float(d.mean()),
                rel=float(rel), rel_ci=(float(lo), float(hi)), p_perm=float(signflip_p(d)), mde=float(mde(d)),
                heading=float(np.mean(ep(pol, "yaw_dev_rms_deg"))), path=float(np.mean(ep(pol, "path_rms"))),
                probing=float(np.mean(ep(pol, "frac_probing"))))


def apply_holm(rows):
    rows = [r for r in rows if r is not None]
    for r, p in zip(rows, holm([r["p_perm"] for r in rows])):
        r["p_holm"] = float(p)
    return rows


def fmt_p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


summary = {}
# ------------------------------------------------------------------ family F: ablations of the two-role rule
ABL = [("tworole_tuned", "two-role rule (full)", r"\checkmark", "adaptive"),
       ("abl_tworole_noturn", "turn-blind information role", "turn-blind", "adaptive"),
       ("abl_tworole_fixedA", r"fixed \SI{120}{\degree} carouselling", r"\checkmark", r"fixed \SI{120}{\degree}"),
       ("abl_tworole_noinfo", "without the information role", "--", "adaptive"),
       ("dropdither_tuned", "neither priced (dropout-only dither)", "--", r"fixed \SI{120}{\degree}"),
       ("abl_tworole_nocar", "without the carouselling role", r"\checkmark", "--"),
       ("never", "neither role (never probe)", "--", "--")]
F = apply_holm([compare("tworole_tuned", n) for n, *_ in ABL[1:]])
Fn = apply_holm([compare("never", n) for n, *_ in ABL if n != "never"])
summary["ablation_vs_full"] = F
summary["ablation_vs_never"] = Fn
byF = {r["pol"]: r for r in F}
byFn = {r["pol"]: r for r in Fn}
def sf(x):
    """Signed interval bound: integer, or one decimal when small, so that no '-0' is printed."""
    return f"{x:+.0f}" if abs(x) >= 1.5 else f"{x:+.1f}"


lines = []
for n, lab, info, car in ABL:
    d = load(n)
    if d is None:
        continue
    drift = np.mean(d["per_episode"]["drift_total"]); head = np.mean(d["per_episode"]["yaw_dev_rms_deg"])
    rn = byFn.get(n)
    vs_never = "--" if rn is None else f"{rn['rel']:+.1f} [{sf(rn['rel_ci'][0])}, {sf(rn['rel_ci'][1])}]"
    rf = byF.get(n)
    vs_full = "--" if rf is None else f"{rf['rel']:+.1f} [{sf(rf['rel_ci'][0])}, {sf(rf['rel_ci'][1])}]"
    pf = "--" if rf is None else fmt_p(rf["p_holm"])
    lines.append(f"{lab} & {info} & {car} & {drift:.3f} & {vs_never} & {vs_full} & {pf} & {head:.1f} \\\\")
tab = (r"""\begin{table*}[t]\centering
\caption{Component ablation of the two-role rule with the original filter on the 192 held-out mixed-domain episodes (drift at reacquisition, which for this filter equals the settled drift to within 1\\%). Each row removes or freezes one part of the rule with all other parameters as selected on the training flights. Changes are relative changes of the mean drift per flight with paired bootstrap 95\% intervals; $p$ compares each variant with the full rule (sign-flip permutation test, Holm-adjusted within this family). Positive changes against the full rule mean the ablated rule drifts more.}\label{tab:ablation}
\footnotesize\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccccccc}\toprule
 & information & carouselling & drift & $\Delta$ vs never & $\Delta$ vs full rule & & heading \\
variant & role & role & (m) & (\%) [95\% CI] & (\%) [95\% CI] & $p_{\text{Holm}}$ & (deg RMS) \\ \midrule
""" + "\n".join(lines) + "\n" + r"""\bottomrule
\end{tabular}
\end{table*}
""")
open(os.path.join(PAPER, "tab_ablation.tex"), "w", encoding="utf-8").write(tab)

# ------------------------------------------------------------------ family G: robustness to sigma and k
SETTINGS = [("nominal", r"nominal ($\sigma=0.5$, $k\in[0.20,0.45]$)", dict(never="never", analytic30="analytic_lam30", dropdither="dropdither_tuned", tworole="tworole_tuned")),
            ("sig0.3", r"$\sigma=\SI{0.3}{m/s^2}$", None), ("sig0.8", r"$\sigma=\SI{0.8}{m/s^2}$", None),
            ("klo", r"$k\in[0.12,0.18]\,\si{s^{-1}}$", None), ("khi", r"$k\in[0.45,0.60]\,\si{s^{-1}}$", None)]
POLS = [("analytic30", "diagonal rule"), ("dropdither", "dropout-only dither"), ("tworole", "two-role rule")]


def fname(tag, files, pol):
    return files[pol] if files else f"rob_{tag}_{pol}"


G = []
for tag, lab, files in SETTINGS:
    for pol, _ in POLS:
        r = compare(fname(tag, files, "never"), fname(tag, files, pol))
        if r is not None:
            r["setting"] = tag; r["policy"] = pol
        G.append(r)
G = apply_holm(G)
summary["robustness"] = G
byG = {(r["setting"], r["policy"]): r for r in G}
lines = []
for tag, lab, files in SETTINGS:
    a = ep(fname(tag, files, "never"))
    if a is None:
        continue
    cells = [lab, f"{a.mean():.2f}"]
    for pol, _ in POLS:
        r = byG.get((tag, pol))
        cells.append("--" if r is None else f"{r['rel']:+.0f} [{r['rel_ci'][0]:+.0f}, {r['rel_ci'][1]:+.0f}] ({fmt_p(r['p_holm'])})")
    r = byG.get((tag, "tworole"))
    cells.append("--" if r is None else f"{r['heading']:.0f}")
    lines.append(" & ".join(cells) + r" \\")
tab = (r"""\begin{table*}[t]\centering
\caption{Robustness to the two unmeasured constants. Drift per flight of never probing (m) and the relative change of drift of each rule against never probing in the same setting (\%, paired bootstrap 95\% interval, Holm-adjusted $p$ over the 15 comparisons in parentheses), 192 paired episodes per cell. The rules keep the parameters selected at the nominal setting. Last column: heading price of the two-role rule.}\label{tab:robust}
\footnotesize\setlength{\tabcolsep}{5pt}
\begin{tabular}{lccccc}\toprule
 & never & diagonal rule & dropout-only dither & two-role rule & two-role heading \\
setting & (m) & $\Delta$ (\%) & $\Delta$ (\%) & $\Delta$ (\%) & (deg RMS) \\ \midrule
""" + "\n".join(lines) + "\n" + r"""\bottomrule
\end{tabular}
\end{table*}
""")
open(os.path.join(PAPER, "tab_robust.tex"), "w", encoding="utf-8").write(tab)

# ------------------------------------------------------------------ continuous carouselling against the two-role rule
summary["continuous_carousel"] = apply_holm([compare("never", "always_A120"), compare("tworole_tuned", "always_A120"),
                                             compare("dropdither_tuned", "always_A120")])
if len(CODES - {None}) > 1:
    print("WARNING: compared files come from different code fingerprints:", CODES)
summary["codes"] = sorted(c for c in CODES if c)
json.dump(summary, open(os.path.join(ROOT, "results", "exp10_summary.json"), "w"), indent=1)
for r in F + Fn + G + [x for x in summary["continuous_carousel"] if x]:
    print(f"{r['pol']:26s} vs {r['ref']:18s} {r['rel']:+6.1f}% [{r['rel_ci'][0]:+.0f},{r['rel_ci'][1]:+.0f}]  p {r['p_perm']:.4f}"
          f" holm {r.get('p_holm', float('nan')):.4f}  heading {r['heading']:.1f}  drift {r['mean']:.3f}")

# ------------------------------------------------------------------ figure: main evaluation metrics
ps.setup()


def boot_mean(x, seed=1):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (NB, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def boot_seeds(M, seed=2):
    """Two-level bootstrap (seeds, then episodes) of the seed-averaged mean."""
    rng = np.random.default_rng(seed)
    S, E = M.shape
    v = np.array([M[rng.integers(0, S, S)][:, rng.integers(0, E, E)].mean() for _ in range(2000)])
    return float(M.mean()), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


A_ROWS = [  # (file or seeds:prefix, label, colour, marker, group)
    ("inertial_never", "inertial-only dead reckoning", ps.INK3, "o", 0),
    ("never", "passive drag filter (never probe)", ps.METHOD["never"], "o", 0),
    ("always_A45", "constant dither 45°", ps.AMP_RAMP(0.35), "s", 1),
    ("always_A90", "constant dither 90°", ps.AMP_RAMP(0.65), "s", 1),
    ("always_A120", "continuous carouselling 120°", ps.AMP_RAMP(0.95), "s", 1),
    ("threshold_0.2", "covariance-gated dither", ps.PALETTE[5], "D", 2),
    ("analyticfull_lam30", "information rule, full covariance", ps.METHOD["analytic_full"], "D", 2),
    ("analytic_lam30", "information rule, diagonal", ps.METHOD["analytic"], "D", 2),
    ("seeds:agent_abs_b075", "SAC from scratch", ps.METHOD["rl_first"], "^", 3),
    ("seeds:agent_res_b075", "SAC residual on the diagonal rule", ps.METHOD["rl_first"], "v", 3),
    ("seeds:agent_v2", "SAC residual, variance-reduced", ps.METHOD["rl"], "v", 3),
    ("dropdither_tuned", "dropout-only dither (this work)", ps.METHOD["dropdither"], "P", 4),
    ("tworole_tuned", "two-role rule (this work)", ps.METHOD["tworole"], "*", 4),
]
METRICS = [("drift_total", "drift per flight (m)", 1.0), ("path_rms", "path error, RMS (m)", 1.0),
           ("yaw_dev_rms_deg", "heading price, RMS (deg)", 1.0), ("frac_probing", "time spent probing (%)", 100.0)]
rows = [r for r in A_ROWS if (seeds(r[0][6:]) is not None if r[0].startswith("seeds:") else load(r[0]) is not None)]
fig, axes = plt.subplots(1, 4, figsize=(7.0, 3.3), sharey=True)
y = np.arange(len(rows))[::-1].astype(float)
groups = [r[4] for r in rows]
for gi in range(1, len(rows)):
    if groups[gi] != groups[gi - 1]:
        for ax in axes:
            ax.axhline(y[gi] + 0.5, color=ps.GRID, lw=0.9, zorder=0)
for ax, (key, xlabel, scale) in zip(axes, METRICS):
    ref = None
    for yi, (name, lab, col, mk, g) in zip(y, rows):
        if name.startswith("seeds:"):
            m, lo, hi = boot_seeds(seeds(name[6:], key))
        else:
            m, lo, hi = boot_mean(ep(name, key))
        m, lo, hi = m * scale, lo * scale, hi * scale
        ax.plot([lo, hi], [yi, yi], color=col, lw=1.3, solid_capstyle="butt", zorder=2)
        ax.plot([m], [yi], mk, color=col, ms=6.5 if mk == "*" else 4.6, mec="white", mew=0.5, zorder=3)
        if name == "never":
            ref = m
    if ref is not None and key in ("drift_total", "path_rms"):
        ax.axvline(ref, color=ps.METHOD["never"], lw=0.8, ls="--", zorder=1)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.tick_params(axis="y", length=0)
    if key in ("yaw_dev_rms_deg", "frac_probing"):
        ax.set_xlim(left=0)
axes[0].set_yticks(y)
axes[0].set_yticklabels([r[1] for r in rows], fontsize=6.8)
for t, r in zip(axes[0].get_yticklabels(), rows):
    if r[4] == 4:
        t.set_fontweight("bold"); t.set_color(ps.INK)
handles = [Line2D([], [], color=ps.METHOD["never"], lw=0.8, ls="--"),
           Line2D([], [], color=ps.INK2, lw=1.3, marker="o", ms=4, mec="white")]
ps.bottom_legend(fig, handles, ["passive drag filter, for reference", "mean with 95% bootstrap interval"], fontsize=6.8)
fig.subplots_adjust(left=0.255, right=0.985, bottom=0.22, top=0.98, wspace=0.14)
ps.save(fig, "main_metrics", FIG)

# ------------------------------------------------------------------ figure: ablation and robustness
fig = plt.figure(figsize=(7.0, 2.9))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.55, 1.45], wspace=0.08)
axa = fig.add_subplot(gs[0]); axb = fig.add_subplot(gs[1], sharey=axa); axc = fig.add_subplot(gs[2])
abl_rows = [(n, lab) for n, lab, *_ in ABL if n != "never" and load(n) is not None]
abl_lab = {"tworole_tuned": "full two-role rule", "abl_tworole_noturn": "turn-blind information role",
           "abl_tworole_fixedA": "fixed 120° carouselling", "abl_tworole_noinfo": "no information role",
           "dropdither_tuned": "unpriced dropout-only dither", "abl_tworole_nocar": "no carouselling role"}
ya = np.arange(len(abl_rows))[::-1].astype(float)
a0 = ep("never")
for yi, (n, _) in zip(ya, abl_rows):
    b = ep(n)
    rel, lo, hi = ratio_ci(a0, b)
    col = (ps.METHOD["tworole"] if n == "tworole_tuned" else ps.INK3 if n == "abl_tworole_nocar"
           else ps.METHOD["dropdither"] if n == "dropdither_tuned" else ps.PALETTE[0])
    axa.barh(yi, rel, height=0.6, color=col, zorder=2)
    axa.errorbar(rel, yi, xerr=[[rel - lo], [hi - rel]], fmt="none", ecolor=ps.INK2, elinewidth=0.8, capsize=1.6, zorder=3)
    axb.barh(yi, np.mean(ep(n, "yaw_dev_rms_deg")), height=0.6, color=col, zorder=2)
axa.axvline(0, color=ps.INK3, lw=0.8)
axa.set_yticks(ya); axa.set_yticklabels([abl_lab[n] for n, _ in abl_rows], fontsize=6.8)
axa.tick_params(axis="y", length=0)
axa.set_xlabel("drift change vs never (%)")
axa.set_title("ablation of the two-role rule", fontsize=7, color=ps.INK2)
axb.tick_params(axis="y", labelleft=False, length=0)
axb.set_xlabel("heading (deg RMS)")
axb.set_xlim(0, 30)
axb.set_title("price", fontsize=7, color=ps.INK2)
for ax in (axa, axb):
    ax.grid(axis="y", visible=False)
# robustness
set_lab = {"nominal": "nominal", "sig0.3": "σ = 0.3", "sig0.8": "σ = 0.8", "klo": "low k", "khi": "high k"}
tags = [t for t, _, f in SETTINGS if ep(fname(t, f, "never")) is not None]
cols = {"analytic30": ps.METHOD["analytic"], "dropdither": ps.METHOD["dropdither"], "tworole": ps.METHOD["tworole"]}
wbar = 0.26
xs = np.arange(len(tags))
for j, (pol, lab) in enumerate(POLS):
    vals, lo_, hi_ = [], [], []
    for t in tags:
        f = dict(SETTINGS[[s[0] for s in SETTINGS].index(t)][2] or {})
        a = ep(fname(t, f or None, "never")); b = ep(fname(t, f or None, pol))
        if a is None or b is None:
            vals.append(np.nan); lo_.append(0); hi_.append(0); continue
        rel, lo, hi = ratio_ci(a, b)
        vals.append(rel); lo_.append(rel - lo); hi_.append(hi - rel)
    axc.bar(xs + (j - 1) * wbar, vals, wbar * 0.9, color=cols[pol], label=lab, zorder=2,
            yerr=[lo_, hi_], error_kw=dict(lw=0.6, capsize=1.2, ecolor=ps.INK2))
axc.axhline(0, color=ps.INK3, lw=0.8)
axc.set_xticks(xs); axc.set_xticklabels([set_lab[t] for t in tags], fontsize=6.8)
axc.set_ylabel("drift change vs never (%)")
axc.set_title("robustness to σ (m/s²) and k", fontsize=7, color=ps.INK2)
axc.yaxis.set_label_position("right"); axc.yaxis.tick_right()
handles = [plt.Rectangle((0, 0), 1, 1, color=ps.METHOD["tworole"]), plt.Rectangle((0, 0), 1, 1, color=ps.PALETTE[0]),
           plt.Rectangle((0, 0), 1, 1, color=ps.INK3)] + \
          [plt.Rectangle((0, 0), 1, 1, color=cols[p]) for p, _ in POLS[:2]]
labels = ["full two-role rule", "ablated variant", "carouselling removed", "diagonal rule", "dropout-only dither"]
ps.bottom_legend(fig, handles, labels, fontsize=6.8)
fig.subplots_adjust(left=0.2, right=0.93, bottom=0.27, top=0.9)
ps.save(fig, "ablation", FIG)
print("saved main_metrics, ablation; wrote tab_ablation.tex, tab_robust.tex")
