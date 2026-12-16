"""Risk-sensitive evaluation of in-dropout carouselling: conditional value at risk (CVaR) of the per-flight outcome.

Confirmatory part: exactly the analysis pre-registered in results/prereg_tail.md, on seeds 781-782
(results/eval/cf_*.json, run by experiments/exp11_posfilter.py confirm).
Exploratory part (same estimator, data already seen): main held-out seeds 777-778, fresh seeds 779-780, the five
environments and the robustness settings.

CVaR_alpha of a per-flight quantity = mean of its ceil((1 - alpha) n) largest values (alpha = 0 gives the mean).
Writes results/exp14_tail.json, results/tex/tab_tail.tex and figures/tail.{pdf,png}.
"""
import os, sys, json, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from probe.stats import signflip_p, holm

ROOT = os.path.join(os.path.dirname(__file__), "..")
EV = os.path.join(ROOT, "results", "eval")
E2 = os.path.join(ROOT, "results", "recover", "eval2")
NB = 10000
ALPHAS = np.round(np.arange(0.0, 0.96, 0.01), 2)


def load(path, key):
    v = np.asarray(json.load(open(path))["per_episode"][key], float)
    return -v if key == "ret" else v


def cvar(x, alpha):
    k = max(1, math.ceil((1 - alpha) * len(x) - 1e-9))
    return float(np.sort(x)[-k:].mean())


def cvar_rows(X, alpha):
    """CVaR along the last axis for a batch of resampled vectors."""
    k = max(1, math.ceil((1 - alpha) * X.shape[-1] - 1e-9))
    return np.sort(X, axis=-1)[..., -k:].mean(-1)


def test_cvar(a, b, alpha=0.9, seed=0):
    """Paired bootstrap of the relative change of CVaR_alpha (b against a), one-sided p for 'b lower'."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (NB, len(a)))
    ca, cb = cvar_rows(a[idx], alpha), cvar_rows(b[idx], alpha)
    r = cb / ca - 1.0
    rel = cvar(b, alpha) / cvar(a, alpha) - 1.0
    p = (1 + np.sum(r >= 0)) / (1 + NB)
    return dict(ref=cvar(a, alpha), val=cvar(b, alpha), rel=100 * rel, lo=100 * np.percentile(r, 2.5),
                hi=100 * np.percentile(r, 97.5), p_one=float(p))


def alpha_star(a, b):
    """Smallest alpha on the grid at which b's CVaR falls below a's (None if never)."""
    for al in ALPHAS:
        if cvar(b, al) < cvar(a, al):
            return float(al)
    return None


def family(ref, pols, key, alpha=0.9):
    rows = []
    for name, d in pols.items():
        r = test_cvar(ref[key], d[key], alpha)
        r["pol"] = name
        rows.append(r)
    for r, ph in zip(rows, holm([r["p_one"] for r in rows])):
        r["p_holm"] = float(ph)
    return rows


out = {}
KEYS = ["drift_settled", "ret"]

# ------------------------------------------------------------------------------------- confirmatory (pre-registered)
CF = {"dither, re-selected": "cf_pos_dropdither_sel", "dither 120": "cf_pos_dropdither_A120",
      "time-gated": "cf_pos_gatedT", "two-role": "cf_pos_tworole"}
L = lambda n: {k: load(os.path.join(EV, n + ".json"), k) for k in KEYS + ["path_rms", "yaw_dev_rms_deg"]}
ref = L("cf_pos_never")
pols = {k: L(v) for k, v in CF.items()}
conf = dict(A=family(ref, pols, "drift_settled"), B=family(ref, pols, "ret"))
conf["mean_cost"] = []
for name, d in pols.items():
    a, b = ref["ret"], d["ret"]
    conf["mean_cost"].append(dict(pol=name, ref=float(a.mean()), val=float(b.mean()), rel=100 * (b.mean() / a.mean() - 1),
                                  p_two=float(signflip_p(b - a))))
conf["mean_drift"] = []
for name, d in pols.items():
    a, b = ref["drift_settled"], d["drift_settled"]
    conf["mean_drift"].append(dict(pol=name, ref=float(a.mean()), val=float(b.mean()), rel=100 * (b.mean() / a.mean() - 1),
                                   p_two=float(signflip_p(b - a))))
for r, ph in zip(conf["mean_drift"], holm([r["p_two"] for r in conf["mean_drift"]])):
    r["p_holm"] = float(ph)
for r, ph in zip(conf["mean_cost"], holm([r["p_two"] for r in conf["mean_cost"]])):
    r["p_holm"] = float(ph)
conf["cvar_levels"] = {name: {str(al): dict(ref=cvar(ref["ret"], al), val=cvar(d["ret"], al))
                              for al in [0.0, 0.5, 0.75, 0.9, 0.95]} for name, d in pols.items()}
conf["alpha_star_cost"] = {name: alpha_star(ref["ret"], d["ret"]) for name, d in pols.items()}
conf["heading"] = {name: float(d["yaw_dev_rms_deg"].mean()) for name, d in pols.items()}
orig = L("cf_never")
conf["filter"] = dict(mean=100 * (ref["drift_settled"].mean() / orig["drift_settled"].mean() - 1),
                      p=float(signflip_p(ref["drift_settled"] - orig["drift_settled"])),
                      cvar=test_cvar(orig["drift_settled"], ref["drift_settled"]))
out["confirm"] = conf

# ------------------------------------------------------------------------------------- exploratory (data already seen)
def sets():
    S = {}
    S["main"] = ({k: load(os.path.join(EV, "pos_never.json"), k) for k in KEYS},
                 {nm: {k: load(os.path.join(EV, f + ".json"), k) for k in KEYS} for nm, f in
                  [("dither, re-selected", "pos_dropdither_sel"), ("dither 120", "pos_dropdither_A120"),
                   ("time-gated", "pos_gatedT"), ("two-role", "pos_tworole_tuned")]})
    S["fresh"] = ({k: load(os.path.join(E2, "pos_never.json"), k) for k in KEYS},
                  {nm: {k: load(os.path.join(E2, f + ".json"), k) for k in KEYS} for nm, f in
                   [("dither, re-selected", "pos_dropdither"), ("dither 120", "pos_dropdither120"), ("time-gated", "pos_tgs")]})
    for e in ["lab", "warehouse", "forest", "urban", "shoreline"]:
        S[e] = ({k: load(os.path.join(EV, f"env_{e}_pos_never.json"), k) for k in KEYS},
                {nm: {k: load(os.path.join(EV, f"env_{e}_pos_{f}.json"), k) for k in KEYS} for nm, f in
                 [("dither 120", "dropdither"), ("time-gated", "gatedT"), ("two-role", "tworole")]})
    for r in ["sig0.3", "sig0.8", "klo", "khi"]:
        S[r] = ({k: load(os.path.join(EV, f"rob_{r}_pos_never.json"), k) for k in KEYS},
                {nm: {k: load(os.path.join(EV, f"rob_{r}_pos_{f}.json"), k) for k in KEYS} for nm, f in
                 [("dither, re-selected", "dropdither_sel"), ("time-gated", "gatedT"), ("two-role", "tworole")]})
    return S


expl = {}
for sname, (r0, P) in sets().items():
    expl[sname] = dict(A=family(r0, P, "drift_settled"), B=family(r0, P, "ret"),
                       alpha_star_cost={nm: alpha_star(r0["ret"], d["ret"]) for nm, d in P.items()},
                       mean_cost={nm: 100 * (d["ret"].mean() / r0["ret"].mean() - 1) for nm, d in P.items()})
out["exploratory"] = expl

# curves for the figure: relative change of CVaR_alpha against alpha
curves = {}
for sname, (r0, P) in [("confirm", (ref, pols))] + [(k, v) for k, v in sets().items() if k in ("main", "fresh", "shoreline", "forest")]:
    curves[sname] = {nm: {key: [100 * (cvar(d[key], al) / cvar(r0[key], al) - 1) for al in ALPHAS] for key in KEYS}
                     for nm, d in P.items()}
out["curves"] = dict(alphas=ALPHAS.tolist(), values=curves)
json.dump(out, open(os.path.join(ROOT, "results", "exp14_tail.json"), "w"), indent=1)

# ------------------------------------------------------------------------------------- print
def fp(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


print("== CONFIRMATORY (seeds 781-782, pre-registered)")
for fam, lab in [("A", "CVaR0.9 settled drift"), ("B", "CVaR0.9 task cost")]:
    for r in conf[fam]:
        print(f"  {lab:22s} {r['pol']:20s} {r['ref']:8.3f} -> {r['val']:8.3f}  {r['rel']:+6.1f}% [{r['lo']:+5.0f},{r['hi']:+5.0f}]  p1={fp(r['p_one'])}  Holm={fp(r['p_holm'])}")
for r in conf["mean_drift"]:
    print(f"  mean settled drift     {r['pol']:20s} {r['ref']:8.3f} -> {r['val']:8.3f}  {r['rel']:+6.1f}%  p2={fp(r['p_two'])} Holm={fp(r['p_holm'])}")
for r in conf["mean_cost"]:
    print(f"  mean task cost         {r['pol']:20s} {r['ref']:8.2f} -> {r['val']:8.2f}  {r['rel']:+6.1f}%  p2={fp(r['p_two'])} Holm={fp(r['p_holm'])}")
print("  alpha* (cost):", conf["alpha_star_cost"])
print("  heading:", {k: round(v, 1) for k, v in conf["heading"].items()})
print("  filter: mean %+.1f%% p=%s ; CVaR0.9 %+.1f%%" % (conf["filter"]["mean"], fp(conf["filter"]["p"]), conf["filter"]["cvar"]["rel"]))
print("  max never drift: %.2f" % ref["drift_settled"].max())
print("\n== EXPLORATORY")
for sname, v in expl.items():
    a = " ".join(f"{r['pol'][:10]} {r['rel']:+.0f}%({fp(r['p_holm'])})" for r in v["A"])
    b = " ".join(f"{r['pol'][:10]} {r['rel']:+.0f}%({fp(r['p_holm'])})" for r in v["B"])
    m = " ".join(f"{k[:10]} {x:+.0f}%" for k, x in v["mean_cost"].items())
    print(f"  {sname:10s} drift CVaR: {a}\n  {'':10s} cost  CVaR: {b}\n  {'':10s} mean cost: {m}  alpha*: {v['alpha_star_cost']}")


# ------------------------------------------------------------------------------------- table and figure
PAPER = os.path.join(ROOT, "results", "tex")  # generated LaTeX fragments
os.makedirs(PAPER, exist_ok=True)
LAB = {"confirm": "confirmatory, seeds 781--782 (pre-registered)", "main": "main, seeds 777--778", "fresh": "fresh, seeds 779--780",
       "sig0.3": r"$\sigma=0.3$", "sig0.8": r"$\sigma=0.8$", "klo": r"$k\in[0.12,0.18]$", "khi": r"$k\in[0.45,0.60]$",
       "lab": "indoor arena", "warehouse": "warehouse", "forest": "forest", "urban": "urban canyon", "shoreline": "shoreline"}


def rng_txt(rows):
    v = [r["rel"] for r in rows]
    ns = sum(r["p_holm"] < 0.05 for r in rows)
    lo, hi = min(v), max(v)
    return f"{lo:+.0f} to {hi:+.0f} & {ns}/{len(rows)}"


lines = [r"\begin{table}[t]\centering",
         r"\caption{Tail risk of the carousels against never probing with the position-state filter, 192 paired episodes per row: range over the carousels of the relative change (\%) of the CVaR$_{0.9}$ (mean of the worst 20 flights) of the settled drift and of the task cost, the number significant after Holm correction (one-sided paired bootstrap), and the change of the mean task cost. Only the first row was pre-registered.}\label{tab:tail}",
         r"\footnotesize\setlength{\tabcolsep}{2.6pt}",
         r"\begin{tabular}{lccccc}\toprule",
         r" & \multicolumn{2}{c}{CVaR$_{0.9}$ drift} & \multicolumn{2}{c}{CVaR$_{0.9}$ cost} & mean cost \\ \cmidrule(lr){2-3}\cmidrule(lr){4-5}",
         r"episodes & change & sig. & change & sig. & change \\ \midrule"]
rows_all = [("confirm", conf, {r["pol"]: r["rel"] for r in conf["mean_cost"]})] + \
           [(k, expl[k], expl[k]["mean_cost"]) for k in ["main", "fresh", "sig0.3", "sig0.8", "klo", "khi", "lab", "warehouse", "forest", "urban", "shoreline"]]
for k, v, mc in rows_all:
    m = list(mc.values())
    lab = LAB[k].replace("confirmatory, seeds 781--782 (pre-registered)", r"seeds 781--782$^{\dagger}$")
    lines.append(f"{lab} & {rng_txt(v['A'])} & {rng_txt(v['B'])} & {min(m):+.0f} to {max(m):+.0f} \\\\")
    if k in ("fresh", "khi"):
        lines.append(r"\midrule")
lines += [r"\bottomrule\end{tabular}", r"\\[2pt]{\footnotesize $^{\dagger}$pre-registered confirmatory test; the other rows re-analyse data already seen.}", r"\end{table}"]
open(os.path.join(PAPER, "tab_tail.tex"), "w").write("\n".join(lines) + "\n")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from probe import plotstyle as ps
ps.setup()
COL = {"dither, re-selected": ps.PALETTE[3], "dither 120": ps.PALETTE[2], "time-gated": ps.PALETTE[6], "two-role": ps.PALETTE[7]}
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.45), sharex=True)
fig.subplots_adjust(left=0.075, right=0.99, top=0.9, bottom=0.3, wspace=0.34)
cv = out["curves"]["values"]
for ax, (sname, key, title) in zip(axes, [("confirm", "drift_settled", "settled drift, seeds 781–782"),
                                          ("confirm", "ret", "task cost, seeds 781–782"),
                                          ("fresh", "ret", "task cost, seeds 779–780")]):
    for nm, c in cv[sname].items():
        ax.plot(ALPHAS, c[key], color=COL[nm], lw=1.3)
    ax.axhline(0, color=ps.INK3, lw=0.8, ls="--")
    ax.set_xlabel(r"risk level $\alpha$ (0 = mean)", fontsize=7)
    ax.set_title(title, fontsize=7.5)
    ax.grid(color=ps.GRID, lw=0.5); ax.tick_params(labelsize=6.5)
axes[0].set_ylabel(r"CVaR$_\alpha$ change vs never (%)", fontsize=7)
for ax, l in zip(axes, "abc"):
    ps.panel_label(ax, l)
handles = [Line2D([], [], color=c, lw=1.3, label=n.replace("dither 120", "dither 120°")) for n, c in COL.items()]
ps.bottom_legend(fig, handles=handles, labels=[h.get_label() for h in handles], ncol=4, y=0.0, fontsize=6.5)
ps.save(fig, "tail", os.path.join(ROOT, "figures"))
print("wrote results/tex/tab_tail.tex and figures/tail")
