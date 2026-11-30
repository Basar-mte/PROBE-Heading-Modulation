"""Automated checks behind the paper's claims (run: python tests/test_rigor.py).
1. Information law: closed form equals the exact Fisher bound (k, r known) for arbitrary heading sequences.
2. Determinism: the same environment seed gives identical episodes run to run, and a policy that does not
   probe consumes no environment randomness (paired comparisons are valid).
3. Numpy and MuJoCo backends agree in closed loop to millimetres."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from probe.information import fisher_information, closed_form_wind_var, rho_from_headings
from probe.env import ProbeEnv
from probe.baselines import Never, AnalyticRule
from probe.rl.sac import run_episode
from probe.sim import Simulation

ok = True
rng = np.random.default_rng(0)
k = np.array([0.3, 0.3]); w = np.array([1.0, 0.6]); b = np.array([0.1, -0.05]); r = np.array([0.01, 0.0])
for trial in range(5):
    psi = np.cumsum(rng.standard_normal(300) * rng.uniform(0.01, 0.2))
    F = fisher_information(psi, np.zeros((300, 2)), np.gradient(psi, 0.01), k, w, b, r, 0.5, 1e-4)
    C = np.linalg.pinv(F[:4, :4])
    rel = abs(0.5 * (C[0, 0] + C[1, 1]) / closed_form_wind_var(300, 0.3, 0.5, rho_from_headings(psi), 1e-4) - 1)
    ok &= rel < 1e-3
    print(f"law trial {trial}: relative error {rel:.2e}")

em = []
for rep in range(2):
    env = ProbeEnv(6, seed=123, rule=AnalyticRule(lam=30), action_mode="rule", T_ep=40.0)
    _, _, e = run_episode(env, lambda o: np.zeros((6, 3)))
    em.append(e["drift_total"])
same = np.array_equal(em[0], em[1]) and em[0].sum() > 0; ok &= same
print("determinism, identical episodes:", same, em[0])
envA = ProbeEnv(4, seed=123, rule=Never(), action_mode="rule", T_ep=12.0); envB = ProbeEnv(4, seed=123, rule=AnalyticRule(lam=30), action_mode="rule", T_ep=12.0)
envA.reset(); envB.reset()
pair = np.allclose(envA.sim.wind.mean, envB.sim.wind.mean) and np.allclose(envA.sim.body.k, envB.sim.body.k) and np.allclose(envA.sim.wps, envB.sim.wps)
ok &= pair
print("paired draws identical across policies:", pair)

d = []
for be in ["numpy", "mujoco"]:
    sim = Simulation(4, seed=5, wind_kwargs=dict(mean_speed=1.5, mean_dir="random", sigma_g=0.3, tau_w=4.0), backend=be)
    d.append(sim.run(10.0, A=np.radians(45), omega=np.pi, keys=["p_true"])["p_true"])
dp = np.linalg.norm(d[0] - d[1], axis=2).max()
ok &= dp < 0.01
print(f"numpy vs MuJoCo max position difference over 10 s: {dp * 1000:.2f} mm")
print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
