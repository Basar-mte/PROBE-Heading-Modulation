"""Sim-to-sim cross-check: numpy rigid body vs MuJoCo on identical seeds and controller.
(run: python tests/test_mujoco.py)"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from probe.sim import Simulation


def run(backend, N=8, T=20.0, A=np.radians(45), seed=5, feed_truth=True):
    sim = Simulation(N, seed=seed, wind_kwargs=dict(mean_speed=1.5, mean_dir="random", sigma_g=0.3, tau_w=4.0),
                     backend=backend, feed_truth=feed_truth)
    t0 = time.time()
    logs = sim.run(T, A=A, omega=2 * np.pi * 0.5)
    return logs, time.time() - t0, sim


if __name__ == "__main__":
    for ft in [True, False]:
        la, ta, sa = run("numpy", feed_truth=ft)
        lb, tb, sb = run("mujoco", feed_truth=ft)
        dp = np.linalg.norm(la["p_true"] - lb["p_true"], axis=2)
        dyaw = np.abs(np.angle(np.exp(1j * (la["yaw_true"] - lb["yaw_true"]))))
        dacc = np.abs(la["acc"] - lb["acc"]).max()
        print(f"feed_truth={ft}: numpy {ta:.1f}s, mujoco {tb:.1f}s")
        print(f"  position difference: mean {dp.mean()*1000:.2f} mm, max {dp.max()*1000:.2f} mm over {la['t'][-1]:.0f} s")
        print(f"  yaw difference: mean {np.degrees(dyaw.mean()):.3f} deg, max {np.degrees(dyaw.max()):.3f} deg")
        print(f"  path err RMS numpy {np.sqrt(np.mean(la['pos_err_true']**2)):.4f}  mujoco {np.sqrt(np.mean(lb['pos_err_true']**2)):.4f}")
        if not ft:
            print(f"  wind err @20s numpy {np.median(la['w_err'][-1]):.3f}  mujoco {np.median(lb['w_err'][-1]):.3f}")
            print(f"  max |acc| difference {dacc:.3e} (noise seeds identical => differences from physics only)")
