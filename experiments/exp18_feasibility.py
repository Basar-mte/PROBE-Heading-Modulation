"""Onboard feasibility: operation counts of the estimator, the decision rule and the carousels, from the structure
of probe/estimator.py (unscented Kalman filter, 2n+1 sigma points, Cholesky per sigma-point set, one 2-D
accelerometer and one 2-D flow update per tick) and the two-role rule (72 candidates, 8x8 posterior per candidate,
every 0.5 s). Counts are multiply-accumulate operations (MAC) per second; they are estimates of order of magnitude,
not measurements on the microcontroller. Writes results/exp18_feasibility.json."""
import os, json

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def ukf_tick(n, m_updates=(2, 2), f_process=40, f_meas=10):
    s = 2 * n + 1
    chol = n ** 3 / 6
    sig = chol + 2 * n * n                     # Cholesky + sigma points
    predict = sig + s * f_process + s * n + s * n * (n + 1) / 2     # propagate, mean, covariance (symmetric)
    upd = 0
    for m in m_updates:
        upd += s * f_meas + s * m + s * m * (m + 1) / 2 + s * n * m + m ** 3 + n * m + n * n * m + sig   # Z, mean, S, C, solve, x, P, new sigma pts
    return predict + upd


if __name__ == "__main__":
    rate = 100.0
    out = {}
    for n, name in [(14, "original filter (14 states)"), (16, "position-state filter (16 states)")]:
        mac = ukf_tick(n)
        out[name] = dict(mac_per_tick=mac, mmac_per_s=mac * rate / 1e6, floats_state=n + n * n + (2 * n + 1) * n)
    # two-role rule: 72 candidates x (8x8 inverse twice ~ 2*8^3/3 + products ~ 2*8^3) + value ~ 200 MAC, every 0.5 s
    cand = 72
    per = 2 * 8 ** 3 / 3 + 2 * 8 ** 3 + 200
    out["two-role rule (every 0.5 s)"] = dict(mac_per_decision=cand * per, mmac_per_s=cand * per * 2 / 1e6)
    out["spin / reciprocating turn (every tick)"] = dict(mac_per_tick=20, mmac_per_s=20 * rate / 1e6)
    # Cortex-M4F at 168 MHz (Crazyflie 2.1, STM32F405): 1 single-precision MAC per cycle at best; assume 25 % efficiency
    budget = 168e6 * 0.25 / 1e6
    out["budget_mmac_per_s_at_25pct"] = budget
    for k, v in list(out.items()):
        if isinstance(v, dict):
            v["share_of_budget_pct"] = 100 * v["mmac_per_s"] / budget
    json.dump(out, open(os.path.join(ROOT, "results", "exp18_feasibility.json"), "w"), indent=1)
    for k, v in out.items():
        print(k, v)
