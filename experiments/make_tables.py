"""Generate the policy and environment tables of the manuscript from the evaluation files.
Writes results/tex/tab_policies.tex and results/tex/tab_envs.tex; a missing result is printed as a red pending mark."""
import sys, os, json, glob
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
EV = os.path.join(ROOT, "results", "eval")
PAPER = os.path.join(ROOT, "results", "tex")  # generated LaTeX fragments
os.makedirs(PAPER, exist_ok=True)
PEND = r"\tbd{}"


def load(name):
    p = os.path.join(EV, name + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def summ(name):
    """Means of heading, probing fraction, drift and path RMS; 'seeds:prefix' averages the seeds."""
    if name.startswith("seeds:"):
        files = sorted(glob.glob(os.path.join(EV, name[6:] + "_s[0-9].json")))
        if not files:
            return None
        ds = [json.load(open(f))["summary"] for f in files]
        return {k: float(np.mean([d[k][0] for d in ds])) for k in ["yaw_dev_rms_deg", "frac_probing", "drift_total", "path_rms"]} | {"n_seeds": len(ds)}
    d = load(name)
    return None if d is None else {k: d["summary"][k][0] for k in ["yaw_dev_rms_deg", "frac_probing", "drift_total", "path_rms"]}


def best_A():
    p = os.path.join(ROOT, "results", "tune_dropdither.json")
    return int(json.load(open(p))["best_A"]) if os.path.exists(p) else None


A_ = best_A()
dd_label = f"dropout-only dither \\SI{{{A_}}}{{\\degree}}" if A_ else "dropout-only dither"
rows = [("inertial only", "inertial_never"), ("never probe", "never"),
        ("always \\SI{20}{\\degree}", "always_A20"), ("always \\SI{45}{\\degree}", "always_A45"), ("always \\SI{90}{\\degree}", "always_A90"),
        ("always \\SI{120}{\\degree} (carousel)", "always_A120"),
        ("threshold 0.35", "threshold_0.35"), ("threshold 0.2", "threshold_0.2"),
        ("diagonal rule $\\mu=10$", "analytic_lam10"), ("diagonal rule $\\mu=30$", "analytic_lam30"), ("diagonal rule $\\mu=100$", "analytic_lam100"),
        ("full-cov. rule $\\mu=30$", "analyticfull_lam30"), ("full-cov. rule $\\mu=100$", "analyticfull_lam100"),
        ("reference-aware rule, tuned", "refaware_tuned"), (dd_label, "dropdither_tuned"), ("two-role rule, tuned", "tworole_tuned"),
        ("SAC residual, first (5 seeds)", "seeds:agent_res_b075"), ("SAC from scratch (5 seeds)", "seeds:agent_abs_b075"),
        ("SAC residual, var.-red. (5 seeds)", "seeds:agent_v2")]
lines = []
for lab, nm in rows:
    s = summ(nm)
    if s is None:
        lines.append(f"{lab} & {PEND} & {PEND} & {PEND} & {PEND} \\\\")
    else:
        lines.append(f"{lab} & {s['yaw_dev_rms_deg']:.1f} & {s['frac_probing']:.2f} & {s['drift_total']:.3f} & {s['path_rms']:.3f} \\\\")
tab = (r"""\begin{table}[t]\centering\caption{Policies on 192 paired episodes of the mixed domain (means; bootstrap intervals and paired tests in Table~\ref{tab:statsA}). Rule parameters and the dropout-dither amplitude were selected on training flights only.}\label{tab:policies}
\footnotesize\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{lcccc}\toprule
policy & heading dev. & probing & drift & path RMS \\
 & RMS (deg) & fraction & (m) & (m) \\ \midrule
""" + "\n".join(lines) + "\n" + r"""\bottomrule
\end{tabular}
\end{table}
""")
open(os.path.join(PAPER, "tab_policies.tex"), "w", encoding="utf-8").write(tab)

envs = ["lab", "warehouse", "forest", "urban", "shoreline"]
erows = [("never", "never"), ("always \\SI{45}{\\degree}", "always45"), ("diagonal rule $\\mu=30$", "analytic30"),
         ("full-cov. rule $\\mu=30$", "analyticfull30"), ("reference-aware rule", "refaware"), ("dropout-only dither", "dropdither"),
         ("two-role rule", "tworole"), ("SAC residual (seed 0)", "agent_res_b075_s0"), ("SAC var.-red. (seed 0)", "agent_v2_s0")]
elines = []
for lab, pn in erows:
    cells = []
    for e in envs:
        d = load(f"env_{e}_{pn}")
        cells.append(PEND if d is None else f"{d['summary']['drift_total'][0]:.2f} ({d['summary']['yaw_dev_rms_deg'][0]:.0f})")
    elines.append(lab + " & " + " & ".join(cells) + " \\\\")
etab = (r"""\begin{table}[t]\centering\caption{Drift per flight (m) in the five environments, 128 paired episodes per cell; heading price in parentheses (deg RMS). Paired tests against never probing are in Table~\ref{tab:statsC}.}\label{tab:envs}
\footnotesize\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{lccccc}\toprule
 & arena & wareh. & forest & urban & shore \\ \midrule
""" + "\n".join(elines) + "\n" + r"""\bottomrule
\end{tabular}
\end{table}
""")
open(os.path.join(PAPER, "tab_envs.tex"), "w", encoding="utf-8").write(etab)
print(tab); print(etab)
