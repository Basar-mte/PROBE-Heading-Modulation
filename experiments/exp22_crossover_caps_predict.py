"""Predictions for the crossover test at further yaw-rate caps, written before any flight of exp22 is simulated.

The crossover law says that a dither starts to leave less drift than a held course once the dropout has lasted about
1.3 to 1.4 periods of the dither, whatever sets the period. Lowering the yaw-rate cap lengthens the period of the
fastest feasible 90 deg dither, so in seconds the crossover should move to longer dropouts in proportion, and in dither
periods it should stay where it is.

Design (exp22_crossover_caps.py): straight corridor with uniform texture, position-state filter, one dropout per flight
imposed by switching the optic flow off at t0 = 14 s for an exact length T. For each cap R in {2, 3, 4} rad/s, with
dither period P_R, and each multiple m in {0.75, 1, 1.5, 2, 3}, a cell of 128 paired flights (hold the course / 90 deg
dither at the fastest frequency within R and 20 rad/s^2) whose lengths are spread evenly over one dither period,
T_i = P_R (m + u_i), u_i = (i + 0.5)/128 - 0.5, so that the phase at which the dropout ends is averaged out, as in the
law. The model's prediction for a cell is mean_i sqrt(V_dither(T_i)) / mean_i sqrt(V_hold(T_i)) - 1, the relative change
of the mean settled drift, from the exact residual model at the simulator's parameters.

A first version of this file (results/exp22_crossover_caps_prediction_v0_superseded.json) planned fixed patch radii and a
first-zero estimate; it was replaced before any flight because the exact model showed that a fixed length tests the end
phase rather than the law, and a pilot (held course only) showed that patch radii set the dropout length too loosely.
Writes results/exp22_crossover_caps_prediction.json (with a UTC time stamp).
"""
import os, sys, json, datetime
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from multiprocessing import Pool
from probe.recovery_theory import residual_exact, omega_max, crossover

ROOT = os.path.join(os.path.dirname(__file__), "..")
NOM = dict(q=0.0025, se=0.085, tau=5.0, sb=0.03, se0=0.03)
A_DEG = 90.0
CAPS = [2.0, 3.0, 4.0]
MULTS = [0.75, 1.0, 1.5, 2.0, 3.0]
NPRED = 32


def lengths(P, m, n):
    u = (np.arange(n) + 0.5) / n - 0.5
    return P * (m + u)


def cell(args):
    R, m = args
    A = np.radians(A_DEG); om = omega_max(A, rate=R); P = 2 * np.pi / om
    T = lengths(P, m, NPRED)
    h = np.array([residual_exact(t, lambda s: 0 * s, NOM["sb"], NOM["se"], NOM["se0"], NOM["tau"], NOM["q"])[0] for t in T])
    d = np.array([residual_exact(t, lambda s: A * np.sin(om * s), NOM["sb"], NOM["se"], NOM["se0"], NOM["tau"], NOM["q"])[0] for t in T])
    return R, m, float(100 * (np.mean(np.sqrt(d)) / np.mean(np.sqrt(h)) - 1))


def smoothed(R):
    A = np.radians(A_DEG); om = omega_max(A, rate=R); P = 2 * np.pi / om
    TT = np.arange(0.2, 4.0 * P + 1e-9, P / 40)
    h = np.array([residual_exact(t, lambda s: 0 * s, NOM["sb"], NOM["se"], NOM["se0"], NOM["tau"], NOM["q"])[0] for t in TT])
    d = np.array([residual_exact(t, lambda s: A * np.sin(om * s), NOM["sb"], NOM["se"], NOM["se0"], NOM["tau"], NOM["q"])[0] for t in TT])
    return R, float(crossover(h, d, TT, P)), float(P), float(om)


if __name__ == "__main__":
    with Pool(10) as p:
        cells = p.map(cell, [(R, m) for R in CAPS for m in MULTS])
        sm = p.map(smoothed, CAPS)
    out = dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), A_deg=A_DEG, nominal=NOM,
               design=dict(t0=14.0, N=128, mults=MULTS, caps=CAPS, seed=31, wind=dict(mean_speed=1.5, sigma_g=0.15, tau_w=4.0)),
               caps={}, cells={})
    for R, Ts, P, om in sm:
        out["caps"][str(R)] = dict(omega=om, period=P, T_star=Ts, T_star_periods=Ts / P)
        print(f"cap {R:.0f} rad/s: omega {om:.3f} rad/s, period {P:.2f} s, crossover {Ts:.2f} s = {Ts / P:.2f} periods")
    for R, m, rel in cells:
        out["cells"][f"{R}|{m}"] = dict(pred_rel=rel, T_center=m * out["caps"][str(R)]["period"])
        print(f"  cap {R:.0f}, {m:4.2f} periods ({m * out['caps'][str(R)]['period']:5.2f} s): predicted change {rel:+6.1f} %")
    out["hypotheses"] = {
        "H1": "Beyond the crossover: at 2 and 3 dither periods the dither lowers the mean settled drift against holding "
              "the course at every cap (one-sided paired sign-flip test, Holm-adjusted over these six cells, 0.05).",
        "H2": "Before the crossover: at 0.75 and 1 dither period the dither does not significantly lower it at any cap "
              "(one-sided test for a reduction, unadjusted p > 0.05 in all six cells), and at 0.75 periods it raises "
              "it (point estimate > 0) at every cap.",
        "H3": "The crossover is fixed in dither periods, not in seconds: in each cap the sign of the change switches "
              "between 1 and 2 periods, so the crossover in seconds at 2 rad/s is about twice that at 4 rad/s.",
        "H4": "Magnitude: the model's predicted change lies inside the 95% paired bootstrap interval of the flight change "
              "in at least 12 of the 15 cells (the drag channel makes measured effects somewhat smaller than the open-loop "
              "model, Section 5.4.1 of the manuscript)."}
    out["analysis"] = ("Relative change of the mean settled drift (dropout start to 1 s after the flow returns), dither "
                       "against hold, per cell, with a 95% paired percentile bootstrap interval of the ratio of means "
                       "(10000 resamples) and a one-sided paired sign-flip permutation test for a reduction.")
    json.dump(out, open(os.path.join(ROOT, "results", "exp22_crossover_caps_prediction.json"), "w"), indent=1)
