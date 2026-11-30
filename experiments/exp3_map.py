"""Map of where probing pays: drift and path error of never / always / analytic
over wind speed x gust intensity x correlation time x path geometry.
Writes results/exp3_map.json (run: python -u experiments/exp3_map.py).
PROBE_MAP_V2=1 adds the dropout-only dither and the tuned two-role rule, records the code fingerprint and the
per-episode drift, runs the cells in a process pool (PROBE_POOL workers) and writes results/exp3_map_v2.json."""
import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

RES = os.path.join(os.path.dirname(__file__), "..", "results")
V2 = os.environ.get("PROBE_MAP_V2") == "1"
OUT = os.path.join(RES, "exp3_map_v2.json" if V2 else "exp3_map.json")
N = int(os.environ.get("PROBE_N_MAP", "48"))
speeds = [0.5, 1.5, 3.0]
gusts = [0.1, 0.4]
taus = [1.0, 16.0]
paths = {"corridor": dict(box=12.0, min_seg=8.0), "winding": dict(box=6.0, min_seg=2.5)}
POLS = ["never", "always45", "analytic30"] + (["dropdither", "tworole"] if V2 else [])


def make_policy(name):
    from probe.baselines import Never, Always, AnalyticRule, DropoutDither
    if name == "never":
        return Never()
    if name == "always45":
        return Always(A_deg=45, f=0.5)
    if name == "analytic30":
        return AnalyticRule(lam=30)
    if name == "dropdither":
        return DropoutDither(json.load(open(os.path.join(RES, "tune_dropdither.json")))["best_A"])
    if name == "tworole":
        from probe.tworole import CarouselTwoRoleRule
        return CarouselTwoRoleRule(**json.load(open(os.path.join(RES, "tune_carousel.json")))["best"])
    raise ValueError(name)


def cell(args):
    pname, v, sg, tau, pol_name = args
    from probe.env import ProbeEnv
    from probe.rl.sac import run_episode
    from experiments.eval_policies import code_hash
    env = ProbeEnv(N, seed=4242, rule=make_policy(pol_name), action_mode="rule", path_kwargs=paths[pname],
                   domain=dict(speed=(v, v + 1e-6), sigma_g=(sg, sg + 1e-6), tau_w=(tau, tau + 1e-6), p_step=0.0))
    ret, cost, em = run_episode(env, lambda o: np.zeros((N, 3)))
    return dict(path=pname, speed=v, sigma_g=sg, tau_w=tau, policy=pol_name,
                drift=float(np.mean(em["drift_total"])), drift_med=float(np.median(em["drift_total"])),
                path_rms=float(np.mean(em["path_rms"])), yaw_dev=float(np.mean(em["yaw_dev_rms_deg"])),
                w_err=float(np.mean(em["w_err_mean"])), n_drop=float(np.mean(em["n_drop"])),
                drop_time=float(np.mean(em["drop_time"])), ret=float(np.mean(ret)),
                probe_cost=float(np.mean(em["probe_cost"])), frac_probing=float(np.mean(em["frac_probing"])),
                code=code_hash(), drift_ep=[float(x) for x in em["drift_total"]])


if __name__ == "__main__":
    cells = [(p, v, sg, tau, pol) for p in paths for v in speeds for sg in gusts for tau in taus for pol in POLS]
    t0 = time.time()
    rows = []
    if V2:
        from multiprocessing import Pool
        with Pool(int(os.environ.get("PROBE_POOL", "6"))) as pool:
            for row in pool.imap_unordered(cell, cells):
                rows.append(row)
                print(json.dumps({k: v for k, v in row.items() if k != "drift_ep"}), f"[{time.time() - t0:.0f}s]", flush=True)
                json.dump(rows, open(OUT, "w"), indent=0)
    else:
        for c in cells:
            rows.append(cell(c))
            print(json.dumps({k: v for k, v in rows[-1].items() if k != "drift_ep"}), f"[{time.time() - t0:.0f}s]", flush=True)
            json.dump(rows, open(OUT, "w"), indent=0)
    print("saved", OUT)
