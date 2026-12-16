"""Pre-specified statistical analysis of the policy evaluations.

Primary endpoint: drift per flight (m). Secondary: path error RMS (m) and heading price (deg RMS).
Families (Holm-Bonferroni within each, alpha = 0.05):
  A  mixed domain, every policy against never probing
  B  learned residual against the diagonal rule (mu = 30) and against learning from scratch
  C  each environment, each probing policy against never probing
  D  ablations of the learned residual (single seed) against the full residual policy, seed 0
Learned policies with several seeds use a two-level bootstrap (seeds x episodes).
Writes results/stats_report.json and results/tex/tab_stats_*.tex.
"""
import os, sys, json, glob
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from probe.stats import paired_summary, hierarchical_diff, holm, bootstrap_ci

ROOT = os.path.join(os.path.dirname(__file__), "..")
EV = os.path.join(ROOT, "results", "eval")
PAPER = os.path.join(ROOT, "results", "tex")  # generated LaTeX fragments
os.makedirs(PAPER, exist_ok=True)
METRICS = [("drift_total", "drift (m)"), ("path_rms", "path RMS (m)"), ("yaw_dev_rms_deg", "heading (deg)")]


CODES = {}


def ep(name, key):
    p = os.path.join(EV, name + ".json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    CODES[name] = d.get("code", "unrecorded")
    return np.asarray(d["per_episode"][key], float)


def seeds(prefix, key, S=5):
    rows = [ep(f"{prefix}_s{s}", key) for s in range(S)]
    rows = [r for r in rows if r is not None]
    if not rows:
        return None
    E = min(len(r) for r in rows)
    return np.stack([r[:E] for r in rows])


def two_group(A, B, n_boot=10000, rng=None):
    """Seed-averaged difference A - B for two learned policies with independent seeds on shared episodes."""
    rng = np.random.default_rng(3) if rng is None else rng
    E = min(A.shape[1], B.shape[1]); A, B = A[:, :E], B[:, :E]
    bs = np.empty(n_boot)
    for i in range(n_boot):
        ei = rng.integers(0, E, E)
        a = A[rng.integers(0, A.shape[0], A.shape[0])][:, ei].mean()
        b = B[rng.integers(0, B.shape[0], B.shape[0])][:, ei].mean()
        bs[i] = a - b
    d = A.mean(axis=0) - B.mean(axis=0)
    from probe.stats import signflip_p
    return dict(diff=float(d.mean()), ci=(float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))),
                rel=float(100 * d.mean() / B.mean()), p_perm=signflip_p(d), S=(int(A.shape[0]), int(B.shape[0])), E=int(E),
                mean=float(A.mean()), ref_mean=float(B.mean()))


def compare(name, ref, key):
    """Policy (single file or 'seeds:prefix') against a reference (single file)."""
    b = ep(ref, key)
    if b is None:
        return None
    if name.startswith("seeds:"):
        A = seeds(name[6:], key)
        if A is None:
            return None
        return hierarchical_diff(A, b)
    a = ep(name, key)
    if a is None:
        return None
    return paired_summary(b, a)


report = {}
# ---------------------------------------------------------------- family A
famA = [("always_A45", "always 45 deg"), ("always_A90", "always 90 deg (0.4 Hz)"), ("threshold_0.2", "covariance threshold 0.2"),
        ("analytic_lam30", "diagonal rule mu=30"), ("analytic_lam100", "diagonal rule mu=100"),
        ("analytic_fa_lam30", "diagonal rule mu=30, no probing in dropouts"),
        ("analyticfull_lam30", "full-covariance rule mu=30"), ("analyticfull_lam100", "full-covariance rule mu=100"),
        ("refaware_tuned", "reference-aware rule (tuned)"), ("refaware_mu30", "reference-aware rule mu=30"),
        ("dropdither_tuned", "dither only in dropouts (amplitude selected on training)"), ("tworole_tuned", "two-role rule (tuned)"),
        ("seeds:agent_res_b075", "learned residual (5 seeds)"), ("seeds:agent_abs_b075", "learned from scratch (5 seeds)"),
        ("seeds:agent_v2", "improved learned residual (5 seeds)"),
        ("inertial_never", "inertial only (no drag model)")]
A = []
for nm, lab in famA:
    row = dict(name=nm, label=lab)
    for key, _ in METRICS:
        r = compare(nm, "never", key)
        if r is not None:
            row[key] = r
    if "drift_total" in row:
        A.append(row)
adj = holm([r["drift_total"]["p_perm"] for r in A]) if A else []
for r, p in zip(A, adj):
    r["drift_total"]["p_holm"] = p
report["A"] = A

# ---------------------------------------------------------------- family B
B = []
R = {k: seeds("agent_res_b075", k) for k, _ in METRICS}
Sc = {k: seeds("agent_abs_b075", k) for k, _ in METRICS}
if R["drift_total"] is not None:
    for ref, lab in [("analytic_lam30", "residual vs diagonal rule mu=30"), ("analyticfull_lam30", "residual vs full-covariance rule mu=30")]:
        row = dict(name=ref, label=lab)
        for key, _ in METRICS:
            b = ep(ref, key)
            if b is not None:
                row[key] = hierarchical_diff(R[key], b)
        if "drift_total" in row:
            B.append(row)
    V2 = {k: seeds("agent_v2", k) for k, _ in METRICS}
    if V2["drift_total"] is not None:
        for ref, lab in [("refaware_tuned", "improved residual vs its base rule (tuned)"), ("analytic_lam30", "improved residual vs diagonal rule mu=30"),
                         ("dropdither_tuned", "improved residual vs dither only in dropouts"), ("tworole_tuned", "improved residual vs two-role rule")]:
            row = dict(name="v2_" + ref, label=lab)
            for key, _ in METRICS:
                b = ep(ref, key)
                if b is not None:
                    row[key] = hierarchical_diff(V2[key], b)
            if "drift_total" in row:
                B.append(row)
        row = dict(name="v2_vs_v1", label="improved residual vs first residual")
        for key, _ in METRICS:
            row[key] = two_group(V2[key], R[key])
        B.append(row)
    if Sc["drift_total"] is not None:
        row = dict(name="scratch", label="residual vs from scratch")
        for key, _ in METRICS:
            row[key] = two_group(R[key], Sc[key])
        B.append(row)
adj = holm([r["drift_total"]["p_perm"] for r in B]) if B else []
for r, p in zip(B, adj):
    r["drift_total"]["p_holm"] = p
report["B"] = B

# ---------------------------------------------------------------- family C
C = []
envs = ["lab", "warehouse", "forest", "urban", "shoreline"]
agent_env = sorted(set(os.path.basename(p).split("_agent_")[1][:-5] for p in glob.glob(os.path.join(EV, "env_*_agent_*.json"))))
for e in envs:
    pols = [("always45", "always 45 deg"), ("analytic30", "diagonal rule mu=30"), ("analyticfull30", "full-covariance rule mu=30"),
            ("refaware", "reference-aware rule (tuned)"), ("dropdither", "dither only in dropouts"), ("tworole", "two-role rule (tuned)")]
    names = {"res_b075_s0": "learned residual, first (seed 0)", "v2_s0": "learned residual, improved (seed 0)"}
    pols += [(f"agent_{t}", names[t]) for t in agent_env if t in names]
    for pn, lab in pols:
        row = dict(env=e, name=pn, label=lab)
        for key, _ in METRICS:
            r = compare(f"env_{e}_{pn}", f"env_{e}_never", key)
            if r is not None:
                row[key] = r
        if "drift_total" in row:
            C.append(row)
adj = holm([r["drift_total"]["p_perm"] for r in C]) if C else []
for r, p in zip(C, adj):
    r["drift_total"]["p_holm"] = p
report["C"] = C

# ---------------------------------------------------------------- family E (rules against each other, pre-registered)
E = []
for nm, ref, lab in [("tworole_tuned", "dropdither_tuned", "two-role rule vs dither only in dropouts"),
                     ("refaware_tuned", "dropdither_tuned", "reference-aware rule vs dither only in dropouts"),
                     ("tworole_tuned", "analytic_lam30", "two-role rule vs diagonal rule mu=30"),
                     ("dropdither_tuned", "analytic_lam30", "dither only in dropouts vs diagonal rule mu=30")]:
    row = dict(name=f"{nm}_vs_{ref}", label=lab)
    for key, _ in METRICS:
        r = compare(nm, ref, key)
        if r is not None:
            row[key] = r
    if "drift_total" in row:
        E.append(row)
adj = holm([r["drift_total"]["p_perm"] for r in E]) if E else []
for r, p in zip(E, adj):
    r["drift_total"]["p_holm"] = p
report["E"] = E

# ---------------------------------------------------------------- family D
D = []
for nm, lab in [("agent_res_meanonly_b075_s0", "mean-only observation"), ("agent_res_nohazard_b075_s0", "no hazard inputs"),
                ("agent_res_norule_b075_s0", "no rule suggestion"), ("agent_res_unc_s0", "unconstrained (task reward only)"),
                ("agent_res_b090_s0", "budget 0.9 m"), ("agent_res_b060_s0", "budget 0.6 m")]:
    row = dict(name=nm, label=lab)
    for key, _ in METRICS:
        r = compare(nm, "agent_res_b075_s0", key)
        if r is not None:
            row[key] = r
    if "drift_total" in row:
        D.append(row)
adj = holm([r["drift_total"]["p_perm"] for r in D]) if D else []
for r, p in zip(D, adj):
    r["drift_total"]["p_holm"] = p
D2 = []
V2s = {k: seeds("agent_v2", k, S=2) for k, _ in METRICS}
for pre, lab in [("agent_v2nopair", "improved residual without paired reward (2 seeds)"), ("agent_v2noshape", "improved residual without shaping (2 seeds)")]:
    X = {k: seeds(pre, k, S=2) for k, _ in METRICS}
    if X["drift_total"] is not None and V2s["drift_total"] is not None:
        row = dict(name=pre, label=lab)
        for key, _ in METRICS:
            row[key] = two_group(X[key], V2s[key])
        D2.append(row)
adj = holm([r["drift_total"]["p_perm"] for r in D2]) if D2 else []
for r, p in zip(D2, adj):
    r["drift_total"]["p_holm"] = p
D += D2
report["D"] = D

codes = sorted(set(CODES.values()))
report["code_versions"] = CODES
print("code versions in the compared files:", codes)
if len([c for c in codes if c != "unrecorded"]) > 1:
    print("WARNING: comparisons mix evaluation files produced by different code versions; pairing is not guaranteed")
json.dump(report, open(os.path.join(ROOT, "results", "stats_report.json"), "w"), indent=1)


# ---------------------------------------------------------------- LaTeX tables
def fmt_p(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def row_tex(label, r):
    d = r["drift_total"]
    lab = label.replace("\\_", "_").replace("_", "\\_").replace("mu=", "$\\mu=$").replace(" deg", "$^\\circ$")
    cells = [lab, f"{d['mean']:.3f}", f"{d['diff']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]", f"{d['rel']:+.1f}"]
    cells.append(fmt_p(d.get("p_holm", d["p_perm"])))
    for key in ["path_rms", "yaw_dev_rms_deg"]:
        cells.append(f"{r[key]['diff']:+.3f}" if key == "path_rms" and key in r else (f"{r[key]['mean']:.1f}" if key in r else "--"))
    return " & ".join(cells) + " \\\\"


def table(rows, caption, label, first="policy"):
    head = (f"\\begin{{table*}}[t]\\centering\\caption{{{caption}}}\\label{{{label}}}\n\\footnotesize\n"
            "\\setlength{\\tabcolsep}{4pt}\\begin{tabular}{lcccccc}\\toprule\n"
            f"{first} & drift (m) & $\\Delta$ drift [95\\% CI] (m) & $\\Delta$ (\\%) & $p_{{\\text{{Holm}}}}$ & $\\Delta$ path (m) & heading (deg) \\\\ \\midrule\n")
    body = "\n".join(row_tex(lab, r) for lab, r in rows)
    return head + body + "\n\\bottomrule\\end{tabular}\\end{table*}\n"


os.makedirs(PAPER, exist_ok=True)
if A:
    open(os.path.join(PAPER, "tab_stats_main.tex"), "w").write(table(
        [(r["label"], r) for r in A],
        "Mixed domain, paired against never probing (192 episodes; learned policies: 5 training seeds, two-level bootstrap over seeds and episodes). "
        "$\\Delta$ is policy minus never; negative is better. $p$: sign-flip permutation test, Holm-adjusted within the family.",
        "tab:statsA"))
if C:
    open(os.path.join(PAPER, "tab_stats_env.tex"), "w").write(table(
        [(f"{ {'lab': 'arena'}.get(r['env'], r['env'])}: {r['label']}", r) for r in C],
        "Five environments, each probing policy paired against never probing in the same environment (128 episodes per cell; Holm across all cells).",
        "tab:statsC", first="environment: policy"))
if B or D:
    open(os.path.join(PAPER, "tab_stats_learned.tex"), "w").write(table(
        [(r["label"], r) for r in B] + [(f"ablation: {r['label']}", r) for r in D],
        "Learned policy against the rules and against learning from scratch (5 seeds each), and single-seed ablations against the full residual policy (seed 0). "
        "$\\Delta$ is the first-named policy minus the reference.",
        "tab:statsB", first="comparison"))

if E:
    open(os.path.join(PAPER, "tab_stats_rules.tex"), "w").write(table(
        [(r["label"], r) for r in E],
        "Rules against each other on the mixed domain (192 paired episodes). $\\Delta$ is the first-named policy minus the reference; "
        "$p$ Holm-adjusted within this family.", "tab:statsE", first="comparison"))

for fam in "ABCED":
    for r in report[fam]:
        d = r["drift_total"]
        print(f"{fam} {r.get('env', ''):10s} {r['label']:38s} diff {d['diff']:+.3f} [{d['ci'][0]:+.3f},{d['ci'][1]:+.3f}] ({d['rel']:+.1f} %) "
              f"p {d['p_perm']:.4f} holm {d.get('p_holm', float('nan')):.4f}" + (f"  MDE {d['mde']:.3f}" if 'mde' in d else f"  seed sd {d.get('seed_sd', 0):.3f}"))
