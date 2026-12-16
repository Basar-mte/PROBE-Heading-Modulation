"""Report for the re-evaluation with the position-state filter (experiments/exp11_posfilter.py).

Primary metric: settled drift (position-error change from a dropout's start to 1 s after the flow returns),
summed over a flight. Also path RMS, heading RMS and the task cost (minus the return). Protocol as in the
manuscript: paired per episode, ratio-of-means bootstrap (10 000) for relative changes, sign-flip permutation
test, Holm within each family.

Writes results/tex/tab_factorial.tex, results/tex/tab_stats_pos.tex, results/tex/tab_envs_pos.tex, results/tex/tab_robust_pos.tex,
results/exp11_summary.json and figures factorial.{pdf,png}, where_pays.{pdf,png}, envs_pos.{pdf,png}."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from probe import plotstyle as ps
from probe.stats import signflip_p, holm

ROOT = os.path.join(os.path.dirname(__file__), "..")
EV = os.path.join(ROOT, "results", "eval")
FIG = os.path.join(ROOT, "figures")
PAPER = os.path.join(ROOT, "results", "tex")  # generated LaTeX fragments
os.makedirs(PAPER, exist_ok=True)
NB = 10000
KEY = "drift_settled"
CODES = {}


def load(name):
    p = os.path.join(EV, name + ".json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    if KEY not in d["per_episode"]:
        return None
    CODES[name] = d.get("code")
    return d


def ep(name, key=KEY):
    d = load(name)
    if d is None:
        return None
    v = np.asarray(d["per_episode"][key], float)
    return -v if key == "ret" else v          # task cost = minus the return


def seeds(prefix, key=KEY, S=5):
    rows = [ep(f"{prefix}_s{s}", key) for s in range(S)]
    rows = [r for r in rows if r is not None]
    return None if not rows else np.stack(rows)


def ratio_ci(a, b, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (NB, len(a)))
    r = b[idx].mean(1) / a[idx].mean(1) - 1.0
    return 100 * (b.mean() / a.mean() - 1), 100 * np.percentile(r, 2.5), 100 * np.percentile(r, 97.5)


def compare(ref, pol, key=KEY):
    a, b = ep(ref, key), ep(pol, key)
    if a is None or b is None:
        return None
    rel, lo, hi = ratio_ci(a, b)
    return dict(ref=ref, pol=pol, key=key, ref_mean=float(a.mean()), mean=float(b.mean()), rel=float(rel), lo=float(lo),
                hi=float(hi), p=float(signflip_p(b - a)))


def family(pairs, key=KEY):
    rows = [r for r in (compare(a, b, key) for a, b in pairs) if r is not None]
    for r, ph in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = float(ph)
    return rows


def boot_mean(x, seed=0):
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), (NB, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def boot_two_level(X, seed=0):
    rng = np.random.default_rng(seed)
    S, n = X.shape
    bs = np.array([X[rng.integers(0, S, S)][:, rng.integers(0, n, n)].mean() for _ in range(2000)])
    return float(X.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def fmt_p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def sf(x):
    return f"{x:+.0f}" if abs(x) >= 1.5 else f"{x:+.1f}"


# policies (name, label, family); the same object is flown with both filters unless marked pos-only
POL = [("never", "never probe", "passive"),
       ("always_A45", "always 45°", "continuous"),
       ("always_A120", "always 120° (carousel)", "continuous"),
       ("analytic_lam30", "diagonal information rule", "information"),
       ("analyticfull_lam30", "full-covariance rule", "information"),
       ("refaware_tuned", "reference-aware rule", "information"),
       ("dropdither_A120", "dropout dither 120°", "carousel"),
       ("dropdither_sel", "dropout dither, re-selected", "carousel"),
       ("tworole_tuned", "two-role rule", "carousel"),
       ("gatedT", "time-gated carousel", "gated"),
       ("gatedU", "recoverability-gated carousel", "gated")]
LEARNED = [("agent_res_b075", "SAC residual (first)"), ("agent_v2", "SAC residual (variance-reduced)")]
summary = {}

# ------------------------------------------------------------------------------------------- factorial table
lines = []
for n, lab, fam in POL:
    cells = []
    for pre in ["", "pos_"]:
        d = load(pre + n)
        if d is None:
            cells.append(["--"] * 4)
            continue
        pe = d["per_episode"]
        cells.append([f"{np.mean(pe[KEY]):.3f}", f"{np.mean(pe['path_rms']):.3f}", f"{np.mean(pe['yaw_dev_rms_deg']):.1f}",
                      f"{-np.mean(pe['ret']):.1f}"])
    lab_t = lab.replace("°", r"$^\circ$")
    lines.append(f"{lab_t} & " + " & ".join(cells[0]) + " & " + " & ".join(cells[1]) + r" \\")
for prefix, lab in LEARNED:
    X = {k: seeds(prefix, k) for k in [KEY, "path_rms", "yaw_dev_rms_deg", "ret"]}
    if X[KEY] is None:
        continue
    lines.append(f"{lab} & {X[KEY].mean():.3f} & {X['path_rms'].mean():.3f} & {X['yaw_dev_rms_deg'].mean():.1f} & "
                 f"{X['ret'].mean():.1f} & -- & -- & -- & -- \\\\")
tab = [r"\begin{table*}[t]\centering",
       r"\caption{Every policy flown with both filters on the same 192 held-out episodes: settled drift per flight (m), path error RMS (m), heading deviation RMS (deg) and task cost (minus the return; lower is better). The dropout dither (re-selected) and the gated carousels were selected under the position-state filter only. Learned policies were trained and evaluated with the original filter (mean over five training seeds).}\label{tab:factorial}",
       r"\footnotesize\setlength{\tabcolsep}{3.5pt}",
       r"\begin{tabular}{lcccccccc}\toprule",
       r" & \multicolumn{4}{c}{original filter (position outside the filter)} & \multicolumn{4}{c}{position-state filter} \\ \cmidrule(lr){2-5}\cmidrule(lr){6-9}",
       r"policy & drift & path & heading & cost & drift & path & heading & cost \\ \midrule"] + lines + [r"\bottomrule\end{tabular}", r"\end{table*}"]
open(os.path.join(PAPER, "tab_factorial.tex"), "w").write("\n".join(tab) + "\n")

# ------------------------------------------------------------------------------------------- statistics families
FAM = {
    "filter": [(n, "pos_" + n) for n, _, _ in POL if load(n) is not None and load("pos_" + n) is not None],
    "probing_pos": [("pos_never", "pos_" + n) for n, _, _ in POL if n != "never" and load("pos_" + n) is not None],
    "probing_orig": [("never", n) for n, _, _ in POL if n != "never" and load(n) is not None],
    "gates": [("pos_dropdither_sel", "pos_gatedT"), ("pos_dropdither_sel", "pos_gatedU"), ("pos_gatedT", "pos_gatedU"),
              ("pos_tworole_tuned", "pos_gatedT")],
}
for key in [KEY, "path_rms", "ret"]:
    summary[key] = {f: family(p, key) for f, p in FAM.items()}
LABEL = {n: lab for n, lab, _ in POL}


def lab_of(name):
    return LABEL.get(name.replace("pos_", ""), name).replace("°", r"$^\circ$")


rows_tex = []
for fam, title in [("filter", "position-state filter against the original filter, same policy"),
                   ("probing_pos", "probing against never probing, position-state filter"),
                   ("probing_orig", "probing against never probing, original filter"),
                   ("gates", "gates and the dither, position-state filter")]:
    rows_tex.append(r"\multicolumn{7}{l}{\emph{" + title + r"}} \\")
    d_rows = {(r["ref"], r["pol"]): r for r in summary[KEY][fam]}
    c_rows = {(r["ref"], r["pol"]): r for r in summary["ret"][fam]}
    for k, r in d_rows.items():
        c = c_rows.get(k)
        name = lab_of(r["pol"]) if fam != "gates" else f"{lab_of(r['pol'])} vs {lab_of(r['ref'])}"
        rows_tex.append(f"{name} & {r['rel']:+.1f} & [{sf(r['lo'])}, {sf(r['hi'])}] & {fmt_p(r['p_holm'])} & "
                        f"{c['rel']:+.1f} & [{sf(c['lo'])}, {sf(c['hi'])}] & {fmt_p(c['p_holm'])} \\\\")
tab = [r"\begin{table*}[t]\centering",
       r"\caption{Paired comparisons on 192 held-out episodes: relative change of the settled drift and of the task cost (\%, ratio-of-means bootstrap interval) with Holm-corrected sign-flip $p$ within each family (block). Negative is better.}\label{tab:statsPos}",
       r"\footnotesize\setlength{\tabcolsep}{4pt}",
       r"\begin{tabular}{lcccccc}\toprule",
       r" & \multicolumn{3}{c}{settled drift} & \multicolumn{3}{c}{task cost} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7}",
       r"comparison & change & 95\% interval & $p_{\text{Holm}}$ & change & 95\% interval & $p_{\text{Holm}}$ \\ \midrule"] + rows_tex + \
      [r"\bottomrule\end{tabular}", r"\end{table*}"]
open(os.path.join(PAPER, "tab_stats_pos.tex"), "w").write("\n".join(tab) + "\n")

# ------------------------------------------------------------------------------------------- environments
ENVS = ["lab", "warehouse", "forest", "urban", "shoreline"]
ENV_LAB = dict(lab="arena", warehouse="warehouse", forest="forest", urban="urban", shoreline="shoreline")
EPOL = [("never", "never"), ("dropdither", "dropout dither 120°"), ("tworole", "two-role rule"), ("gatedT", "time-gated carousel")]
env_rows, env_sum = [], {}
for e in ENVS:
    cells = []
    for pre in ["", "pos_"]:
        for n, _ in EPOL:
            x = ep(f"env_{e}_{pre}{n}")
            cells.append("--" if x is None else f"{x.mean():.2f}")
    env_rows.append(f"{ENV_LAB[e]} & " + " & ".join(cells) + r" \\")
    env_sum[e] = {"filter_never": compare(f"env_{e}_never", f"env_{e}_pos_never"),
                  "probe_pos": family([(f"env_{e}_pos_never", f"env_{e}_pos_{n}") for n, _ in EPOL[1:]])}
tab = [r"\begin{table*}[t]\centering",
       r"\caption{Settled drift per flight (m) in the five environments, 192 held-out episodes each, with both filters.}\label{tab:envsPos}",
       r"\footnotesize\setlength{\tabcolsep}{4pt}",
       r"\begin{tabular}{lcccccccc}\toprule",
       r" & \multicolumn{4}{c}{original filter} & \multicolumn{4}{c}{position-state filter} \\ \cmidrule(lr){2-5}\cmidrule(lr){6-9}",
       r"environment & never & dither 120$^\circ$ & two-role & time-gated & never & dither 120$^\circ$ & two-role & time-gated \\ \midrule"] + env_rows + \
      [r"\bottomrule\end{tabular}", r"\end{table*}"]
open(os.path.join(PAPER, "tab_envs_pos.tex"), "w").write("\n".join(tab) + "\n")
summary["envs"] = env_sum

# ------------------------------------------------------------------------------------------- robustness
ROBS = [("sig0.3", r"$\sigma=0.3$"), ("sig0.8", r"$\sigma=0.8$"), ("klo", r"$k\in[0.12,0.18]$"), ("khi", r"$k\in[0.45,0.60]$")]
RPOL = [("dropdither_sel", "dropout dither"), ("tworole", "two-role rule"), ("gatedT", "time-gated carousel")]
rob_rows, rob_sum = [], {}
for r, rlab in ROBS:
    fam = family([(f"rob_{r}_pos_never", f"rob_{r}_pos_{n}") for n, _ in RPOL])
    famc = family([(f"rob_{r}_pos_never", f"rob_{r}_pos_{n}") for n, _ in RPOL], "ret")
    rob_sum[r] = dict(drift=fam, cost=famc)
    nv = ep(f"rob_{r}_pos_never")
    cells = ["--" if nv is None else f"{nv.mean():.3f}"]
    for n, _ in RPOL:
        x = next((q for q in fam if q["pol"] == f"rob_{r}_pos_{n}"), None)
        c = next((q for q in famc if q["pol"] == f"rob_{r}_pos_{n}"), None)
        cells.append("--" if x is None else f"{x['rel']:+.0f} ({fmt_p(x['p_holm'])})")
        cells.append("--" if c is None else f"{c['rel']:+.0f}")
    rob_rows.append(f"{rlab} & " + " & ".join(cells) + r" \\")
tab = [r"\begin{table*}[t]\centering",
       r"\caption{Robustness to the two unmeasured constants with the position-state filter: settled drift of never probing (m), and the change of settled drift (\%, Holm $p$ within each setting) and of the task cost (\%) of each probing policy against never probing; parameters kept at their nominal selections. 192 held-out episodes per setting.}\label{tab:robustPos}",
       r"\footnotesize\setlength{\tabcolsep}{4pt}",
       r"\begin{tabular}{lccccccc}\toprule",
       r" & never & \multicolumn{2}{c}{dropout dither} & \multicolumn{2}{c}{two-role rule} & \multicolumn{2}{c}{time-gated carousel} \\ \cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
       r"setting & drift & drift & cost & drift & cost & drift & cost \\ \midrule"] + rob_rows + [r"\bottomrule\end{tabular}", r"\end{table*}"]
open(os.path.join(PAPER, "tab_robust_pos.tex"), "w").write("\n".join(tab) + "\n")
summary["robust"] = rob_sum

# ------------------------------------------------------------------------------------------- where probing pays
dt = ep("never", "drop_time")
BINS = [(0.01, 3), (3, 6), (6, 10), (10, 100)]
WP = [("never", "never probe"), ("dropdither_A120", "dropout dither 120°"), ("gatedT", "time-gated carousel")]
wp = {}
for pre in ["", "pos_"]:
    for n, _ in WP:
        x = ep(pre + n)
        if x is None:
            continue
        wp[pre + n] = [boot_mean(x[(dt >= lo) & (dt < hi)]) for lo, hi in BINS]
summary["where_pays"] = dict(bins=BINS, n=[int(((dt >= lo) & (dt < hi)).sum()) for lo, hi in BINS], values=wp)
json.dump(summary, open(os.path.join(ROOT, "results", "exp11_summary.json"), "w"), indent=1)

# ------------------------------------------------------------------------------------------- figures
ps.setup()
C_ORIG, C_POS = ps.INK3, ps.PALETTE[1]

# factorial: four panels, two markers per policy
rows = [(n, lab) for n, lab, _ in POL if load(n) is not None or load("pos_" + n) is not None]
fig, axes = plt.subplots(1, 4, figsize=(7.0, 3.3), sharey=True)
fig.subplots_adjust(left=0.235, right=0.985, top=0.93, bottom=0.2, wspace=0.12)
y = np.arange(len(rows))[::-1].astype(float)
for ax, (key, title) in zip(axes, [(KEY, "settled drift (m)"), ("path_rms", "path error RMS (m)"),
                                   ("yaw_dev_rms_deg", "heading RMS (deg)"), ("ret", "task cost")]):
    for yi, (n, lab) in zip(y, rows):
        for pre, col, dy, mk in [("", C_ORIG, 0.17, "o"), ("pos_", C_POS, -0.17, "s")]:
            x = ep(pre + n, key)
            if x is None:
                continue
            m, lo, hi = boot_mean(x)
            ax.errorbar(m, yi + dy, xerr=[[m - lo], [hi - m]], fmt=mk, ms=3.2, color=col, ecolor=col, elinewidth=0.9, capsize=1.4)
    for yl, (prefix, lab) in zip([y.min() - 1.0, y.min() - 2.0], LEARNED):
        X = seeds(prefix, key)
        if X is not None:
            m, lo, hi = boot_two_level(X)
            ax.errorbar(m, yl + 0.17, xerr=[[m - lo], [hi - m]], fmt="o", ms=3.2, color=C_ORIG, ecolor=C_ORIG, elinewidth=0.9, capsize=1.4)
    ax.set_title(title, fontsize=7.5)
    ax.grid(axis="x", color=ps.GRID, lw=0.6)
    ax.tick_params(axis="x", labelsize=6.5)
ylab = [lab for _, lab in rows]
yt = list(y)
for k, (prefix, lab) in enumerate(LEARNED):
    if seeds(prefix) is not None:
        yt.append(y.min() - 1.0 - k); ylab.append(lab)
axes[0].set_yticks(yt); axes[0].set_yticklabels(ylab, fontsize=6.6)
axes[0].set_ylim(min(yt) - 0.7, max(yt) + 0.7)
handles = [Line2D([], [], marker="o", ls="", color=C_ORIG, ms=4, label="original filter (position outside the filter)"),
           Line2D([], [], marker="s", ls="", color=C_POS, ms=4, label="position-state filter")]
ps.bottom_legend(fig, handles=handles, labels=[h.get_label() for h in handles], ncol=2, y=0.01)
ps.save(fig, "factorial", FIG)

# where probing pays: settled drift by total dropout time per flight
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=False)
fig.subplots_adjust(left=0.08, right=0.99, top=0.9, bottom=0.27, wspace=0.22)
xs = np.arange(len(BINS))
cols = {"never": ps.INK2, "dropdither_A120": ps.METHOD.get("dropdither", ps.PALETTE[2]), "gatedT": ps.PALETTE[6]}
for ax, pre, title in [(axes[0], "", "original filter"), (axes[1], "pos_", "position-state filter")]:
    for j, (n, lab) in enumerate(WP):
        if pre + n not in wp:
            continue
        v = np.array(wp[pre + n])
        off = (j - 1) * 0.22
        ax.bar(xs + off, v[:, 0], width=0.21, color=cols[n], zorder=2)
        ax.errorbar(xs + off, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor=ps.INK2, elinewidth=0.7, capsize=1.2, zorder=3)
    ax.set_xticks(xs); ax.set_xticklabels([(f"{lo:g}–{hi:g} s" if lo >= 1 else f"< {hi:g} s") if hi < 100 else f"> {lo:g} s" for lo, hi in BINS], fontsize=6.8)
    ax.set_xlabel("total dropout time per flight", fontsize=7)
    ax.set_title(title, fontsize=7.5)
    ax.grid(axis="y", color=ps.GRID, lw=0.6)
axes[0].set_ylabel("settled drift per flight (m)", fontsize=7)
ymax = max(axes[0].get_ylim()[1], axes[1].get_ylim()[1])
for ax in axes:
    ax.set_ylim(0, ymax)
handles = [Patch(color=cols[n], label=lab) for n, lab in WP]
ps.bottom_legend(fig, handles=handles, labels=[h.get_label() for h in handles], ncol=3, y=0.01)
ps.save(fig, "where_pays", FIG)

# environments: relative change of settled drift against never probing (same filter), both filters
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
fig.subplots_adjust(left=0.08, right=0.99, top=0.9, bottom=0.3, wspace=0.08)
ecol = {"dropdither": ps.METHOD.get("dropdither", ps.PALETTE[2]), "tworole": ps.METHOD.get("tworole", ps.PALETTE[1]), "gatedT": ps.PALETTE[6]}
xe = np.arange(len(ENVS))
for ax, pre, title in [(axes[0], "", "original filter"), (axes[1], "pos_", "position-state filter")]:
    for j, (n, lab) in enumerate(EPOL[1:]):
        for i, e in enumerate(ENVS):
            a, b = ep(f"env_{e}_{pre}never"), ep(f"env_{e}_{pre}{n}")
            if a is None or b is None:
                continue
            rel, lo, hi = ratio_ci(a, b)
            xx = xe[i] + (j - 1) * 0.25
            ax.bar(xx, rel, width=0.24, color=ecol[n], zorder=2)
            ax.errorbar(xx, rel, yerr=[[rel - lo], [hi - rel]], fmt="none", ecolor=ps.INK2, elinewidth=0.7, capsize=1.2, zorder=3)
    ax.axhline(0, color=ps.INK3, lw=0.8)
    ax.set_xticks(xe); ax.set_xticklabels([ENV_LAB[e] for e in ENVS], fontsize=6.8)
    ax.set_title(title, fontsize=7.5)
    ax.grid(axis="y", color=ps.GRID, lw=0.6)
axes[0].set_ylabel("settled drift vs never probing (%)", fontsize=7)
handles = [Patch(color=ecol[n], label=lab) for n, lab in EPOL[1:]]
ps.bottom_legend(fig, handles=handles, labels=[h.get_label() for h in handles], ncol=3, y=0.01)
ps.save(fig, "envs_pos", FIG)

codes = set(CODES.values())
print("code fingerprints:", codes)
for key in [KEY, "ret"]:
    print(f"\n==== {key}")
    for f, rows_ in summary[key].items():
        for r in rows_:
            print(f"  [{f}] {r['pol']:24s} vs {r['ref']:20s} {r['ref_mean']:7.3f} -> {r['mean']:7.3f}  {r['rel']:+6.1f}% [{r['lo']:+6.1f},{r['hi']:+6.1f}]  Holm p={r['p_holm']:.4f}")
print("\nwhere probing pays (settled drift by total dropout time):", summary["where_pays"]["n"])
for k, v in wp.items():
    print(f"  {k:22s} " + "  ".join(f"{m:.3f}" for m, _, _ in v))
