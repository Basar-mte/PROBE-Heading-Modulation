"""Write the real-data validation subsection (results/tex/s6b_euroc.tex) from results/exp19_euroc.json, so the text always
matches the analysed flights. The carouselling law's slope depends on each flight's own bias, so the text reports the
per-flight fits and the pooled fit normalised by each flight's ground-truth bias (see exp19_euroc.py)."""
import os, json
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
E = json.load(open(os.path.join(ROOT, "results", "exp19_euroc.json")))
seqs = sorted(E["sequences"])
nf = len(seqs)
dur = sum(v["duration"] for v in E["sequences"].values())
dx, dy = E["drag"]["x"], E["drag"]["y"]
raw, cal = E["carousel"]["raw"], E["carousel"]["calibrated"]
Ts = ("2.0", "4.0", "6.0", "8.0")
Tl = ("4.0", "6.0", "8.0")                       # lengths with a usable spread of headings
bgt = dict(zip(seqs, E["bias_body_plane_rms"]))
esc = lambda s: s.replace("_", r"\_")
words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
flights = "one flight" if nf == 1 else f"{words.get(nf, nf)} flights"
names = ", ".join(esc(s) for s in seqs)
fin = lambda xs: [x for x in xs if np.isfinite(x)]
sci = lambda x: "%.1fe%d" % (x / 10 ** np.floor(np.log10(x)), np.floor(np.log10(x)))


def rng(xs, nd=2, unit=None):
    a, b = round(min(xs), nd), round(max(xs), nd)
    if unit is None:
        return f"{a:.{nd}f}" if a == b else f"{a:.{nd}f}--{b:.{nd}f}"
    return rf"\SI{{{a:.{nd}f}}}{{{unit}}}" if a == b else rf"\SIrange{{{a:.{nd}f}}}{{{b:.{nd}f}}}{{{unit}}}"


def listing(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


pct = lambda a: rf"\SIrange{{{100 * min(a):.0f}}}{{{100 * max(a):.0f}}}{{\percent}}"

# information law, per flight
inf = E["information"]
pf = inf["per_flight"]
agree = [s for s in seqs if s in pf and pf[s]["loglog_slope"] >= 0.9]
other = [s for s in seqs if s in pf and pf[s]["loglog_slope"] < 0.9]
slope_items = ["%.2f on %s" % (pf[s]["loglog_slope"], esc(s)) for s in agree]
info_txt = (f"with log--log slopes of {listing(slope_items)} against the law's~1" if agree else "")
for s in other:
    info_txt += (f". {esc(s)} barely turns: its heading spans only \\SI{{{E['sequences'][s]['heading_range_deg']:.0f}}}{{\\degree}}, and its windows reach "
                 f"$1/(1-\\rho^{{2}})$ of \\num{{{sci(pf[s]['x_max'])}}}, where the estimate grew more slowly (slope {pf[s]['loglog_slope']:.2f})")
info_txt += f". Over all {inf['windows']} windows the slope was {inf['loglog_slope']:.2f}"

# carouselling law, per flight and normalised
per = {s: [raw[T]["per_flight"][s] for T in Ts if s in raw[T]["per_flight"]] for s in seqs}
r2max = [max(fin([f["R2_binned"] for f in per[s]])) for s in seqs]
hold = {s: fin([f["implied_beta_hold"] for f in per[s]]) for s in seqs}
dev = [h / bgt[s] - 1 for s in seqs for h in hold[s]]
slope_beta = {s: fin([raw[T]["per_flight"][s]["implied_beta"] for T in Tl if s in raw[T]["per_flight"]]) for s in seqs}
nslope = [raw[T]["normalised"]["c1"] for T in Tl]
nr2 = [raw[T]["normalised"]["R2_binned"] for T in Tl]
n2 = raw["2.0"]["normalised"]["c1"]
rd2min = min(f["rho_d_min"] for f in raw["2.0"]["per_flight"].values())
cal_slope = [cal[T]["normalised"]["c1"] for T in Ts]
low = min(seqs, key=lambda s: E["sequences"][s]["heading_range_deg"])
low_rd = min(raw[T]["per_flight"][low]["rho_d_min"] for T in Tl if low in raw[T]["per_flight"])
others_sb = [s for s in seqs if s != low]

# recovery, normalised
recb = [raw[T]["recovery_normalised"]["removed_balanced"] for T in Ts]
recu = [raw[T]["recovery_normalised"]["removed_unbalanced"] for T in Ts]
rho = [raw[T]["recovery"]["corr_spearman_mu_vs_residual_share"] for T in Ts]
rho_cal = max(abs(cal[T]["recovery"]["corr_spearman_mu_vs_residual_share"]) for T in Ts)

bias_list = listing([f"{bgt[s]:.2f}" for s in seqs])
r2_list = listing([f"{r:.2f}" for r in r2max])
hold_list = listing([rng(hold[s]) for s in seqs])
sb_list = listing([f"{rng(slope_beta[s], unit='m/s^2')} on {esc(s)}" for s in others_sb])

tex = rf"""\subsubsection{{Replay on real flight data}}\label{{sec:euroc}}
To test the laws on real sensor errors, we replayed real IMU data from the EuRoC MAV dataset \cite{{burri2016}}. The vehicle is a hexacopter of about \SI{{1.5}}{{kg}} with an ADIS16448 IMU sampled at \SI{{200}}{{Hz}}, and the ground truth gives the Vicon-based pose, velocity and IMU biases of the sensor. The data cover {flights} ({names}; \SI{{{dur:.0f}}}{{s}} in total). Nothing in these flights was commanded for this study: the headings are those flown by the dataset's operators, and the indoor air is still. Dropouts were imposed on windows of the flights, as if the optic flow had failed (Fig.~\ref{{fig:euroc}}). The slope of the carouselling law depends on each flight's own bias, so that law was fitted per flight and pooled only after dividing by each flight's scale.

\emph{{Drag model.}} The body-plane specific force was linear in the body-plane velocity, with binned $R^{{2}}$ of {dx['R2_binned']:.2f} and {dy['R2_binned']:.2f} and $k=\num{{{dx['k']:.2f}}}$ and $\SI{{{dy['k']:.2f}}}{{s^{{-1}}}}$. The in-band residual was \SIrange{{{min(dx['sigma_100Hz'], dy['sigma_100Hz']):.2f}}}{{{max(dx['sigma_100Hz'], dy['sigma_100Hz']):.2f}}}{{m/s^2}} per \SI{{100}}{{Hz}} sample, inside the range swept in simulation.

\emph{{Information law.}} Per \SI{{{inf['T']:.0f}}}{{s}} window, we estimated wind and bias by least squares; the true wind is zero. The mean square of the wind estimate grew as $1/(1-\rho^{{2}})$ of the window's headings, {info_txt}.

\emph{{Carouselling law.}} We dead-reckoned the uncalibrated accelerometer, whose own bias is the body-fixed error; by the ground truth it is {bias_list}~\si{{m/s^2}} on the {flights}. Within each flight, the squared drift through a dropout was linear in $\rho_d^{{2}}$ of the headings flown (binned $R^{{2}}$ up to {r2_list}). The level of that line at a held heading ($\rho_d=1$) implied $|\vect\beta|$ of {hold_list}~\si{{m/s^2}}, within \SIrange{{{100 * min(dev):.0f}}}{{{100 * max(dev):.0f}}}{{\percent}} of the ground-truth bias on every flight and at every dropout length from 2 to \SI{{8}}{{s}} with enough windows for a fit. Divided by each flight's own $(|\vect\beta|T^{{2}}/2)^{{2}}$, the squared drift of all {flights} fell on one line in $\rho_d^{{2}}$ with slope {rng(nslope)} at 4 to \SI{{8}}{{s}}, against the law's~1, which has no free parameter ($R^{{2}}$ {rng(nr2)}). At \SI{{2}}{{s}}, where the headings barely turn ($\rho_d\ge{rd2min:.2f}$), the slope was {n2:.2f}. Since the normalised slope hardly changed from 4 to \SI{{8}}{{s}}, the raw slope grew as $T^{{4}}$, as $a_1=(T^{{2}}/2)^{{2}}\,\mathbb E|\vect\beta|^{{2}}$ requires. The bias implied by the slope alone was {sb_list}, but {rng(slope_beta[low], unit='m/s^2')} on {esc(low)}, which barely turns ($\rho_d\ge{low_rd:.2f}$), so that its slope rests on a narrow range of headings. With the bias calibrated at take-off, the normalised slope fell to between \num{{{min(cal_slope):.2f}}} and \num{{{max(cal_slope):.2f}}}, as it should when the body-fixed error is removed.

\emph{{Recovery law.}} With each flight's drift scaled as above, the correction from the velocity error at reacquisition, $\delta p-\tfrac T2\delta v$, removed {pct(recb)} of the squared drift when the heading was balanced about the dropout's midpoint (lower half of $|\tilde m|$). When it was not, it removed {pct(recu)}. The rank correlation between the imbalance and the share left was {min(rho):.2f} to {max(rho):.2f}. With the bias calibrated, the balance mattered much less (correlation at most {rho_cal:.2f}).

These are a larger vehicle's real errors, in still air, with incidental headings. They test the structure of the laws, not the nano-quadrotor's constants.

\begin{{figure*}}[t]\centering\safefig{{euroc}}
\caption{{The laws on real flight data (EuRoC MAV, {flights}). (a) Drag model: body-plane specific force against body-plane velocity, binned means and least-squares lines. (b) Information law: mean square of the wind estimate per window (true wind zero) against $1/(1-\rho^{{2}})$ of its headings, binned, with a line of slope one. (c) Carouselling law: mean squared open-loop drift, divided by each flight's $(|\vect\beta|T^{{2}}/2)^{{2}}$ from its ground-truth bias, against $\rho_d^{{2}}$ of the dropout headings. It is shown with the accelerometer's own bias as the body-fixed error (\SI{{4}}{{s}} and \SI{{6}}{{s}} dropouts) and with the bias calibrated (\SI{{6}}{{s}}); the black line of slope one is the law, with no free parameter. (d) Recovery law: share of the scaled squared drift removed by the correction at reacquisition against the imbalance of the heading phasor about the dropout's midpoint.}}
\label{{fig:euroc}}
\end{{figure*}}
"""
os.makedirs(os.path.join(ROOT, "results", "tex"), exist_ok=True)
open(os.path.join(ROOT, "results", "tex", "s6b_euroc.tex"), "w", encoding="utf-8").write(tex)
print(tex)
