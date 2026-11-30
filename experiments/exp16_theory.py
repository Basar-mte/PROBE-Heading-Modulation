"""Numerical checks of the theoretical results (Propositions 1-2, Corollaries 1-2 of the manuscript).

1. Proposition 1(b), anisotropic drag: closed-form eigenvalues of the wind information against the exact Schur
   complement, 500 random heading sets; worst-axis information of a sinusoidal dither for kx/ky = 1.2.
2. Proposition 2, centred form: identity with the original form and the floor q T^3/12 on 2000 random heading
   histories; equality for balanced histories; independent Monte Carlo (Euler integration, regression of dp on dv).
3. Carouselling and recovery against a constant error at T = 6 s: phasor-centroid offset and residual over the floor.
4. Corollary 2 (crossover law), long-dropout limit: slow-error residual ratio against J0(A)^2 and the two-term
   expansion; pre-correction drift ratio; exact kappa in the slow-error limit.
Writes results/exp16_theory.json.
"""
import json
import os
import sys

import numpy as np
from scipy.special import jv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from probe.recovery_theory import (crossover, information_eigs, omega_max, residual_centroid,  # noqa: E402
                                   wiener_ratio_expansion, wiener_residual)


def Rm(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def moments_num(T, psi, n=20001):
    t = np.linspace(0, T, n)
    u = np.exp(1j * psi(t))
    return np.trapezoid(u, t), np.trapezoid((T - t) * u, t)


def V_prop2(T, m1, m2, sb, q):
    return float(sb**2 * abs(m2)**2 + q * T**3 / 3
                 - abs(sb**2 * m2 * np.conj(m1) + q * T**2 / 2)**2 / (sb**2 * abs(m1)**2 + q * T))


def mc_residual(T, psi, sb, q, rng, M=200000, dt=0.01):
    n = int(round(T / dt))
    t = (np.arange(n) + 0.5) * dt
    u = np.exp(1j * psi(t))
    beta = sb * (rng.standard_normal(M) + 1j * rng.standard_normal(M))
    dv = np.zeros(M, complex)
    dp = np.zeros(M, complex)
    for k in range(n):
        w = np.sqrt(q * dt) * (rng.standard_normal(M) + 1j * rng.standard_normal(M))
        dp += dv * dt + 0.5 * u[k] * beta * dt**2
        dv += u[k] * beta * dt + w
    g = np.vdot(dv, dp) / np.vdot(dv, dv)
    return float(np.mean(abs(dp - g * dv)**2) / 2)


def main():
    rng = np.random.default_rng(16)
    out = {}

    # 1. anisotropic information law
    worst = 0.0
    for _ in range(500):
        N = int(rng.integers(5, 200))
        psi = rng.uniform(-np.pi, np.pi, N) * rng.uniform(0, 1) + rng.uniform(0, 6)
        kx, ky, s = rng.uniform(0.05, 0.6), rng.uniform(0.05, 0.6), rng.uniform(0.1, 1)
        K = np.diag([kx, ky])
        F = np.zeros((4, 4))
        for p in psi:
            H = np.hstack([K @ Rm(p).T, np.eye(2)])
            F += H.T @ H / s**2
        Fw = F[:2, :2] - F[:2, 2:] @ np.linalg.solve(F[2:, 2:], F[2:, :2])
        ev = np.sort(np.linalg.eigvalsh(Fw))
        pred = np.array(information_eigs(psi, kx, ky, s))
        worst = max(worst, float(np.max(np.abs(ev - pred)) / np.max(ev)))
    aniso = {}
    for Adeg in [30, 60, 90, 120, 138, 180]:
        A = np.radians(Adeg)
        kb2, dl = (1.2**2 + 1) / 2, (1.2**2 - 1) / 2
        iso = kb2 * (1 - jv(0, A)**2)
        aniso[Adeg] = float((iso - abs(dl) * abs(jv(0, 2 * A) - jv(0, A)**2)) / iso)
    out["info_aniso"] = {"max_rel_eig_error": worst, "worst_axis_over_iso_kx_ky_1.2": aniso}
    print("1.", out["info_aniso"])

    # 2. centred form of Proposition 2 and its floor
    worst, below, ratios = 0.0, 0, []
    for _ in range(2000):
        T = rng.uniform(0.5, 20)
        K = int(rng.integers(1, 6))
        amp, fr, ph = rng.uniform(0, 3, K), rng.uniform(0.05, 3, K), rng.uniform(0, 2 * np.pi, K)
        psi = lambda t: (amp[:, None] * np.sin(fr[:, None] * t[None, :] + ph[:, None])).sum(0)
        m1, m2 = moments_num(T, psi)
        sb, q = rng.uniform(0.005, 0.3), rng.uniform(1e-4, 1e-2)
        a, b = V_prop2(T, m1, m2, sb, q), residual_centroid(T, m1, m2, sb, q)
        worst = max(worst, abs(a - b) / a)
        below += int(a < q * T**3 / 12 * (1 - 1e-9))
        ratios.append(a / (q * T**3 / 12))
    T, sb, q = 6.0, 0.03, 0.0025
    cases = {
        "hold": lambda t: 0 * t,
        "dither_90_zero_phase": lambda t: np.pi / 2 * np.sin(2.55 * t),
        "out_and_back_120": lambda t: 2 * np.pi / 3 * np.sin(np.pi * t / T),
        "symmetric_dither_90": lambda t: np.pi / 2 * np.cos(2.55 * (t - T / 2)),
        "full_turn_360": lambda t: 2 * np.pi * t / T,
    }
    eq = {}
    for name, psi in cases.items():
        m1, m2 = moments_num(T, psi, 200001)
        eq[name] = V_prop2(T, m1, m2, sb, q) / (q * T**3 / 12)
    mc = {}
    for name in ["hold", "dither_90_zero_phase", "out_and_back_120"]:
        m1, m2 = moments_num(T, cases[name], 200001)
        mc[name] = {"formula": V_prop2(T, m1, m2, sb, q), "monte_carlo": mc_residual(T, cases[name], sb, q, rng)}
    out["recover_centroid"] = {"n_histories": 2000, "max_rel_identity_error": worst, "n_below_floor": below,
                               "min_ratio_to_floor": float(min(ratios)), "equality_cases_ratio_to_floor": eq,
                               "monte_carlo": mc}
    print("2.", out["recover_centroid"])

    # 3. constant error at T = 6 s, yaw-rate-limited dithers, sigma_beta = 0.085, q = 0.0025
    const = {}
    for Adeg in [90, 120]:
        A = np.radians(Adeg)
        om = omega_max(A)
        m1, m2 = moments_num(6.0, lambda t: A * np.sin(om * t), 200001)
        mu = m2 - 3.0 * m1
        const[Adeg] = {"omega": om, "centroid_offset_s": float(abs(mu / m1)),
                       "ratio_to_floor": V_prop2(6.0, m1, m2, 0.085, 0.0025) / (0.0025 * 6.0**3 / 12)}
    out["constant_error_T6"] = const
    print("3.", const)

    # 4. long-dropout limit of the slow-error ratio, pre-correction ratio, exact kappa
    lim = {}
    for Adeg in [30, 60, 90, 120, 135]:
        A = np.radians(Adeg)
        row = {"J0sq": float(jv(0, A)**2)}
        for xc in [20, 40, 80, 160]:
            xs = np.linspace(xc - np.pi, xc + np.pi, 9)[:-1]
            row[f"R_mean_x{xc}"] = float(np.mean([wiener_residual(x, A) / (x**5 / 320) for x in xs]))
            row[f"pre_ratio_mean_x{xc}"] = float(np.mean([wiener_residual(x, A, pre=True) / (x**5 / 20) for x in xs]))
        xg = np.arange(0.2, 40, 0.05)
        dith = np.array([wiener_residual(x, A) for x in xg])
        row["kappa_exact"] = crossover(xg**5 / 320, dith, xg, 2 * np.pi) / (2 * np.pi)
        lim[Adeg] = row
    exp = []
    A = np.pi / 2
    for x in [320.0, 320.8, 321.6, 1280.0, 1280.8, 1281.6, 1282.4]:
        R = wiener_residual(x, A, n_per=60) / (x**5 / 320)
        two = wiener_ratio_expansion(x, A)
        exp.append({"x": x, "R": R, "two_term": two, "first_order_exact": R - jv(0, A)**2,
                    "first_order_pred": two - jv(0, A)**2})
    out["long_dropout"] = {"ratios": lim, "expansion_A90": exp}
    print("4.", json.dumps(out["long_dropout"], indent=1)[:3000])

    with open(os.path.join(ROOT, "results", "exp16_theory.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
