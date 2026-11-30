"""WP2: information law, identifiability per manoeuvre, periodic Riccati.
Writes results/exp1_information.json (run: python experiments/exp1_information.py)."""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from scipy.special import j0
from probe.information import (fisher_information, crlb, manoeuvre, closed_form_wind_var, small_A_wind_var,
                               rho_from_headings, direction_var_from_wind_cov, speed_var_from_wind_cov,
                               periodic_riccati_wind_var, averaged_riccati_wind_var, periodic_riccati_wind_var_mg,
                               averaged_riccati_wind_var_mg, bessel_harmonics, PARAM_NAMES)

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "exp1_information.json")
res = {}

k = np.array([0.30, 0.30])
theta_w = np.radians(50.0)
wmag = 1.5
w = wmag * np.array([np.cos(theta_w), np.sin(theta_w)])
b = np.array([0.10, -0.05])
r = np.array([0.010, 0.0])
sa, sf = 0.5, 0.04
dt = 0.01
prior_var = np.array([4.0, 4.0, 0.04, 0.04, 0.0225, 0.0225, 1e-4, 1e-4])
res["setup"] = dict(k=k.tolist(), w=w.tolist(), b=b.tolist(), r=r.tolist(), sigma_a=sa, sigma_f=sf, dt=dt,
                    prior_std=np.sqrt(prior_var).tolist())

# ---------------------------------------------------------------- (a) per-manoeuvre identifiability
T = 4.0
cases = [
    ("hover", dict()),
    ("straight 0.7 m/s", dict(name="straight")),
    ("lateral 0.3 m/s", dict(name="lateral")),
    ("rotation 0.5 rad/s", dict(name="rotation")),
    ("offset turn", dict(name="offset_turn")),
    ("dither 15 deg", dict(name="dither", A=np.radians(15))),
    ("dither 30 deg", dict(name="dither", A=np.radians(30))),
    ("dither 60 deg", dict(name="dither", A=np.radians(60))),
    ("dither 30 deg moving", dict(name="dither_moving", A=np.radians(30))),
    ("dither 30 + lateral", dict(name="dither+lateral", A=np.radians(30))),
]
man = {}
for label, kw in cases:
    name = kw.pop("name", "hover")
    t, psi, v, om = manoeuvre(name, T=T, dt=dt, **kw)
    F = fisher_information(psi, v, om, k, w, b, r, sa, sf)
    C = crlb(F, prior_var=prior_var)
    std = np.sqrt(np.diag(C))
    Pw = C[0:2, 0:2]
    ev = np.linalg.eigvalsh(F[:6, :6])
    man[label] = dict(
        std={n: float(s) for n, s in zip(PARAM_NAMES, std)},
        dir_std_deg=float(np.degrees(np.sqrt(direction_var_from_wind_cov(Pw, w)))),
        speed_std=float(np.sqrt(speed_var_from_wind_cov(Pw, w))),
        gain={n: float(np.sqrt(pv) / s) for n, s, pv in zip(PARAM_NAMES, std, prior_var)},
        eig_F6=ev.tolist(),
        rho=float(rho_from_headings(psi)),
    )
    print(f"{label:24s} dir {man[label]['dir_std_deg']:7.2f} deg  |w| {man[label]['speed_std']:.3f}  "
          f"b {std[2]:.3f}  k {std[4]:.3f}  r {std[6]*100:.2f} cm  rho {man[label]['rho']:.3f}  "
          f"eigF6 min {ev[0]:.2e} / {ev[1]:.2e}")
res["manoeuvres"] = man

# ---------------------------------------------------------------- (b) direction error vs amplitude and window
A_grid = np.radians(np.geomspace(2.0, 180.0, 40))
N_win = 200
out = dict(A_deg=np.degrees(A_grid).tolist(), exact_full=[], exact_known_k=[], closed_form=[], small_A=[])
for A in A_grid:
    t, psi, v, om = manoeuvre("dither", T=N_win * dt, dt=dt, A=A, omega=2 * np.pi * 0.5)
    F = fisher_information(psi, v, om, k, w, b, r, sa, sf)
    C = crlb(F, prior_var=prior_var)
    out["exact_full"].append(float(np.degrees(np.sqrt(direction_var_from_wind_cov(C[:2, :2], w)))))
    # k known: drop k rows/cols
    idx = [0, 1, 2, 3, 6, 7]
    Ck = np.linalg.pinv(F[np.ix_(idx, idx)] + np.diag(1 / prior_var[idx]))
    out["exact_known_k"].append(float(np.degrees(np.sqrt(direction_var_from_wind_cov(Ck[:2, :2], w)))))
    rho = rho_from_headings(psi)
    out["closed_form"].append(float(np.degrees(np.sqrt(closed_form_wind_var(N_win, k[0], sa, rho, sf) / wmag ** 2))))
    out["small_A"].append(float(np.degrees(np.sqrt(small_A_wind_var(N_win, k[0], sa, A, sf) / wmag ** 2))))
    # unregularised, k known, nuisance v: direct test of the closed form
    idx4 = [0, 1, 2, 3]
    C4 = np.linalg.pinv(F[np.ix_(idx4, idx4)])
    out.setdefault("exact_noprior", []).append(float(np.degrees(np.sqrt(direction_var_from_wind_cov(C4[:2, :2], w)))))
out["J0_knee_deg"] = float(np.degrees(2.4048))
res["direction_vs_A"] = out
rel = np.abs(np.array(out["exact_noprior"]) / np.array(out["closed_form"]) - 1)
print(f"direction CRLB (no prior) vs closed form: max rel error over A: {rel.max():.3%}")

T_grid = np.geomspace(0.5, 32.0, 25)
out = dict(T_s=T_grid.tolist(), exact_full=[], closed_form=[])
for Tw in T_grid:
    t, psi, v, om = manoeuvre("dither", T=Tw, dt=dt, A=np.radians(30), omega=2 * np.pi * 0.5)
    F = fisher_information(psi, v, om, k, w, b, r, sa, sf)
    C = crlb(F, prior_var=prior_var)
    out["exact_full"].append(float(np.degrees(np.sqrt(direction_var_from_wind_cov(C[:2, :2], w)))))
    rho = rho_from_headings(psi)
    out["closed_form"].append(float(np.degrees(np.sqrt(closed_form_wind_var(len(psi), k[0], sa, rho, sf) / wmag ** 2))))
res["direction_vs_T"] = out

# ---------------------------------------------------------------- (c) rho law for irregular heading sequences
rng = np.random.default_rng(0)
seqs = {}
tt = np.arange(0, 4.0, dt)
seqs["sinusoid 30deg"] = np.radians(30) * np.sin(2 * np.pi * 0.5 * tt)
seqs["triangle 30deg"] = np.radians(30) * (2 / np.pi) * np.arcsin(np.sin(2 * np.pi * 0.5 * tt))
seqs["square 30deg"] = np.radians(30) * np.sign(np.sin(2 * np.pi * 0.5 * tt))
seqs["random walk"] = np.cumsum(rng.standard_normal(len(tt)) * 0.05)
seqs["slow rotation 0.3 rad/s"] = 0.3 * tt
seqs["full rotation"] = 2 * np.pi * tt / 4.0
rho_check = {}
for name, psi in seqs.items():
    v = np.zeros((len(psi), 2)); om = np.gradient(psi, dt)
    F = fisher_information(psi, v, om, k, w, b, r, sa, 1e-4, nuisance=True)
    idx = [0, 1, 2, 3]
    C = np.linalg.pinv(F[np.ix_(idx, idx)])
    rho = rho_from_headings(psi)
    cf = closed_form_wind_var(len(psi), k[0], sa, rho, 1e-4)
    rho_check[name] = dict(rho=float(rho), fim_var=float(0.5 * (C[0, 0] + C[1, 1])), closed_form_var=float(cf))
    print(f"rho-law {name:26s} rho {rho:.3f}  FIM var {rho_check[name]['fim_var']:.4f}  closed {cf:.4f}  ratio {rho_check[name]['fim_var'] / cf:.4f}")
res["rho_law"] = rho_check

# ---------------------------------------------------------------- (d) periodic Riccati: optimal frequency vs tau_w
sigma_w = 0.4
A_r = np.radians(30)
sig_eff = np.sqrt(sa ** 2 + k[0] ** 2 * sf ** 2)
tau_list = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
f_grid = np.geomspace(0.03, 3.0, 22)
ric = dict(tau_w=tau_list, f_hz=f_grid.tolist(), Pw=[], Pw_avg_closed=[], knee_hz=[], opt_hz_priced=[], price_c=[])
t0 = time.time()
for tau in tau_list:
    row = []
    for f in f_grid:
        om = 2 * np.pi * f
        period = 1 / f
        n_per = int(np.ceil((8 * tau + 2.0) / period)) + 6
        Pw = periodic_riccati_wind_var_mg(A_r, om, tau, sigma_w, k[0], sig_eff, dt=dt, bias_rw=2e-3, n_periods_settle=n_per, settle_time=300.0)
        row.append(float(Pw))
    row = np.array(row)
    ric["Pw"].append(row.tolist())
    ric["Pw_avg_closed"].append(float(averaged_riccati_wind_var_mg(A_r, tau, sigma_w, k[0], sig_eff, dt)))
    asym = row[-1]
    knee = f_grid[np.argmax(row <= 1.1 * asym)]
    ric["knee_hz"].append(float(knee))
    print(f"tau_w {tau:5.1f}s: Pw asym {asym:.4f} (closed {ric['Pw_avg_closed'][-1]:.4f})  knee {knee:.3f} Hz  "
          f"Pw at 0.03Hz {row[0]:.4f}   [{time.time() - t0:.0f}s]")
# priced optimum: J = Pw / sigma_w^2 + c (A omega / omega_ref)^2 with omega_ref = 2 pi * 1 Hz
for c in [0.05, 0.2, 0.8]:
    opts = []
    for i, tau in enumerate(tau_list):
        row = np.array(ric["Pw"][i])
        J = row / sigma_w ** 2 + c * (A_r * 2 * np.pi * f_grid / (2 * np.pi * 1.0)) ** 2
        opts.append(float(f_grid[np.argmin(J)]))
    ric["opt_hz_priced"].append(opts)
    ric["price_c"].append(c)
    print(f"priced optimum c={c}: {['%.3f' % o for o in opts]}")
res["riccati"] = ric
res["bessel_harmonics_30deg"] = {str(n_): float(a_) for n_, a_ in bessel_harmonics(np.radians(30)).items()}
res["bessel_harmonics_60deg"] = {str(n_): float(a_) for n_, a_ in bessel_harmonics(np.radians(60)).items()}

os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(res, open(OUT, "w"), indent=1)
print("saved", OUT)
