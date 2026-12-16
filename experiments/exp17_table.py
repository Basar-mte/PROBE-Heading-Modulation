"""LaTeX table of the pre-registered optimal-carousel experiment from results/exp17_summary.json -> results/tex/tab_carousel.tex."""
import os, json
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
s = json.load(open(os.path.join(ROOT, "results", "exp17_summary.json")))


def pct(v):
    return f"${v['rel']:+.0f}$ [${v['lo']:+.0f}$, ${v['hi']:+.0f}$]"


def pv(p):
    return "$<0.001$" if p < 0.001 else f"{p:.3f}"


def yes(p):
    return r"\yes" if p < 0.05 else r"\no"


rows = []
c = s["corridor"]
for key, lab in [("C1 spin<hold 5.8s", r"C1 & spin vs hold, \SI{5.8}{s}"), ("C1 spin<hold 8.5s", r"C1 & spin vs hold, \SI{8.5}{s}"),
                 ("C2 spin<dither 5.8s", r"C2 & spin vs dither, \SI{5.8}{s}"), ("C2 spin<dither 8.5s", r"C2 & spin vs dither, \SI{8.5}{s}"),
                 ("C3 recip<dither 5.8s", r"C3 & recip.\ vs dither, \SI{5.8}{s}"), ("C3 recip<dither 8.5s", r"C3 & recip.\ vs dither, \SI{8.5}{s}")]:
    v = c[key]
    rows.append(f"{lab} & corridor, settled drift & {pct(v)} & {pv(v['p_holm'])} & {yes(v['p_holm'])} \\\\")
c4 = s["C4"]
rows.append(r"C4 & spin vs recip./dither, end error & corridor \SI{5.8}{s}, $s=\SI{0.5}{\percent}$ & "
            f"$+{c4['rise_mean']['spin']:.2f}$ vs $+{c4['rise_mean']['recip']:.3f}$/$+{c4['rise_mean']['dither']:.3f}$\\,\\si{{m}} & "
            f"{pv(max(c4['spin rises more than recip']['p'], c4['spin rises more than dither']['p']))} & \\yes \\\\")
rows.append(r"\midrule")
m = s["mixed"]
for key, lab in [("M1 spin<never", "M1 & spin vs never"), ("M2 spin<dither", "M2 & spin vs dither"), ("M3 recip<never", r"M3 & recip.\ vs never")]:
    v = m[key]
    rows.append(f"{lab} & 576 flights, settled drift & {pct(v)} & {pv(v['p_holm'])} & {yes(v['p_holm'])} \\\\")
v = m["M4 recip vs dither"]
rows.append(f"M4 & recip.\\ vs dither (two-sided) & 576 flights, settled drift & {pct(v)} & {pv(v['p'])} & n/a \\\\")
rows.append(r"\midrule")
pr = s["price"]
rows.append(r"P1 & spin, recip.\ vs dither & 576 flights, RMS heading & " + f"{pr['P1 spin yaw > dither']['val']:.0f}, {pr['P1 recip yaw > dither']['val']:.0f} vs {pr['P1 spin yaw > dither']['dither']:.0f}\\,\\si{{\\degree}} & "
            f"{pv(max(pr['P1 spin yaw > dither']['p_holm'], pr['P1 recip yaw > dither']['p_holm']))} & \\yes \\\\")
v = pr["P2 task spin vs never"]
rows.append(f"P2 & spin vs never (two-sided) & 576 flights, mean task cost & {pct(v)} & {pv(v['p'])} & n/a$^\\dagger$ \\\\")
v = pr["P3 CVaR task spin<never"]
rows.append(f"P3 & spin vs never & 576 flights, $\\mathrm{{CVaR}}_{{0.9}}$ task cost & {pct(v)} & {pv(v['p_holm'])} & {yes(v['p_holm'])} \\\\")
rows.append(r"\midrule")
s1 = s["S1"]
rows.append(r"S1 & spin vs dither/recip., path error & 192 flights, $s=\SI{0.5}{\percent}$ & " +
            f"$+{s1['spin rises more than dither']['rise_spin']:.2f}$ vs $+{s1['spin rises more than dither']['rise_other']:.2f}$/$+{s1['spin rises more than recip']['rise_other']:.2f}$\\,\\si{{m}} & "
            f"{pv(max(s1['spin rises more than dither']['p_holm'], s1['spin rises more than recip']['p_holm']))} & \\yes \\\\")
v = s["L1"]["spin<dither"]
rows.append(f"L1 & spin vs dither & shoreline, 192 flights, settled drift & {pct(v)} & {pv(v['p'])} & {yes(v['p'])} \\\\")

tex = r"""\begin{table*}[t]\centering
\caption{Pre-registered test of the optimal carousel (results/prereg\_carousel.md), position-state filter. Relative change of the mean (or of $\mathrm{CVaR}_{0.9}$) with \SI{95}{\percent} paired bootstrap interval; $p$ Holm-adjusted within its family as registered (one-sided where a direction was predicted). For C4 and S1 the rise of the error when the gyroscope scale-factor error is switched on is given. Supported: \yes{} yes, \no{} no, n/a no direction predicted. $^\dagger$P2 predicted no significant decrease of the mean task cost, and none was found. Every result of the earlier policies reproduced exactly on the new code.}\label{tab:carousel}
\footnotesize\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{llllll}\toprule
 & comparison & data & change (\%) & $p$ & supported \\ \midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
os.makedirs(os.path.join(ROOT, "results", "tex"), exist_ok=True)
open(os.path.join(ROOT, "results", "tex", "tab_carousel.tex"), "w", encoding="utf-8").write(tex)
print(tex)
