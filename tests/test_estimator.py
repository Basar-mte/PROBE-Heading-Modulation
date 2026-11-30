"""WP3 smoke test: closed-loop UKF, passive vs dithered (run: python tests/test_estimator.py)."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from probe.sim import Simulation


def run(N=64, T=30.0, A=0.0, omega=2 * np.pi * 0.5, dv=0.0, seed=1, label=""):
    sim = Simulation(N, seed=seed, wind_kwargs=dict(mean_speed=1.5, mean_dir="random", sigma_g=0.4, tau_w=4.0))
    t0 = time.time()
    logs = sim.run(T, A=A, omega=omega, dv=dv)
    el = time.time() - t0
    dt = sim.dt
    print(f"--- {label}: N={N} T={T}s A={np.degrees(A):.0f}deg dv={dv}  wall {el:.1f}s "
          f"({el / (T / dt) / N * 1e6:.0f} us per env-tick)")
    for ts in [2, 5, 10, 20, 30]:
        i = min(int(ts / dt) - 1, len(logs["t"]) - 1)
        print(f"  t={ts:4.0f}s  |w err| med {np.median(logs['w_err'][i]):.3f} m/s   dir err RMS {np.degrees(np.sqrt(np.mean(logs['dir_err'][i] ** 2))):6.1f} deg"
              f"   sqrt(Pw) med {np.sqrt(np.median(logs['Pw'][i])):.3f}   v err med {np.median(logs['v_err'][i]):.3f}")
    kerr = np.abs(logs["k_hat"][-1] - sim.body.k[:, :2])
    berr = np.abs(logs["b_hat"][-1] - logs["b_true"][-1])
    print(f"  final |k err| med {np.median(kerr):.3f} (true 0.30)   |b err| med {np.median(berr):.3f}  sqrt(Pb) {np.sqrt(np.median(logs['Pb'][-1])):.3f}")
    nees = sim.est.nees(sim.body.v[:, :2], sim.wind.value2(), sim.body.k[:, :2], sim.sens.b_acc, sim.sens.lever)
    print(f"  NEES at end: mean {np.mean(nees):.2f} (10 states -> expect ~10)   median {np.median(nees):.2f}")
    print(f"  dropouts per env {sim.drop_count.mean():.2f}, total dropout time {sim.drop_duration.mean():.1f}s, drift per dropout {np.sum(sim.drift_total) / max(np.sum(sim.drop_count), 1):.3f} m")
    print(f"  true path err RMS {np.sqrt(np.mean(logs['pos_err_true'] ** 2)):.3f} m   est pos err final med {np.median(logs['est_err'][-1]):.3f} m")
    print(f"  yaw dev RMS {np.degrees(np.sqrt(np.mean(logs['yaw_dev'] ** 2))):.1f} deg")
    return sim, logs


if __name__ == "__main__":
    run(A=0.0, label="passive")
    run(A=np.radians(30), label="dither 30deg 0.5Hz")
    run(A=np.radians(30), dv=0.25, label="dither + lateral 0.25 m/s")
