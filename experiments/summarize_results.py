"""Print the numbers the manuscript quotes, from the result files.
Usage: python experiments/summarize_results.py"""
import os, json, glob
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")
EV = os.path.join(ROOT, "results", "eval")


def load(name):
    p = os.path.join(EV, name + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def row(name):
    d = load(name)
    if d is None:
        return None
    s = d["summary"]
    return dict(name=name, n=d["n"], yaw=s["yaw_dev_rms_deg"][0], probing=s["frac_probing"][0],
                drift=s["drift_total"], path=s["path_rms"], werr=s["w_err_mean"][0], cost=s["probe_cost"][0])


def paired(a, b, key="drift_total"):
    da, db = load(a), load(b)
    if da is None or db is None:
        return None
    x = np.asarray(da["per_episode"][key]); y = np.asarray(db["per_episode"][key])
    n = min(len(x), len(y)); d = y[:n] - x[:n]
    rng = np.random.default_rng(0)
    bs = np.array([rng.choice(d, n).mean() for _ in range(2000)])
    return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), 100 * d.mean() / x[:n].mean()


print("=== mixed domain (paired episodes) ===")
names = ["inertial_never", "never", "always_A20", "always_A45", "always_A90", "threshold_0.8", "threshold_0.5", "threshold_0.35",
         "threshold_0.2", "analytic_lam3", "analytic_lam10", "analytic_lam30", "analytic_lam100", "analytic_lam300",
         "analyticfull_lam10", "analyticfull_lam30", "analyticfull_lam100", "analyticfull_lam300"]
names += sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(EV, "agent_*.json")))
print(f"{'policy':28s} {'n':>4s} {'yaw':>6s} {'prob':>5s} {'drift [CI]':>22s} {'path [CI]':>22s} {'w err':>6s} {'price':>6s}")
for nm in names:
    r = row(nm)
    if r:
        print(f"{r['name']:28s} {r['n']:4d} {r['yaw']:6.1f} {r['probing']:5.2f} {r['drift'][0]:6.3f} [{r['drift'][1]:.3f},{r['drift'][2]:.3f}] "
              f"{r['path'][0]:6.3f} [{r['path'][1]:.3f},{r['path'][2]:.3f}] {r['werr']:6.3f} {r['cost']:6.3f}")
print("\n=== paired differences vs never (drift, path) ===")
for nm in names:
    if nm == "never":
        continue
    for key in ["drift_total", "path_rms"]:
        p = paired("never", nm, key)
        if p:
            print(f"{nm:28s} {key:11s} {p[0]:+.3f} [{p[1]:+.3f},{p[2]:+.3f}]  ({p[3]:+.1f} %)")

print("\n=== environments ===")
envs = ["lab", "warehouse", "forest", "urban", "shoreline"]
pols = ["never", "always45", "analytic30", "analytic100", "analyticfull30", "analyticfull100"] + sorted(set(os.path.basename(p)[4:].split("_agent_")[1][:-5]
                                                                         for p in glob.glob(os.path.join(EV, "env_*_agent_*.json"))))
for e in envs:
    for pn in pols:
        nm = f"env_{e}_{pn}" if not pn.startswith("res_") and not pn.startswith("abs_") else f"env_{e}_agent_{pn}"
        r = row(nm)
        if r:
            print(f"{e:10s} {pn:22s} drift {r['drift'][0]:6.3f} [{r['drift'][1]:.3f},{r['drift'][2]:.3f}]  path {r['path'][0]:6.3f}  yaw {r['yaw']:5.1f}  probing {r['probing']:.2f}")

p2 = os.path.join(ROOT, "results", "exp2_summary.json")
if os.path.exists(p2):
    S = json.load(open(p2))
    print("\n=== estimator ===")
    for k_, v_ in S.items():
        if k_.startswith("conv/") or k_.startswith("step/"):
            print(f"{k_:28s} t_conv {v_.get('t_conv_dir10')}  dir_final {v_.get('dir_rms_deg_final'):.1f}  werr_final {v_.get('w_err_rms_final'):.3f}  nees_w {v_.get('nees_w_final'):.2f}"
                  + (f"  t_reconv {v_.get('t_reconverge')}" if 't_reconverge' in v_ else ""))
    mc = S.get("mc_vs_crlb")
    if mc:
        print("A_deg", mc["A_deg"]); print("MC 2s", [round(r[0], 1) for r in mc["dir_rms_mc"]]); print("CRLB 2s", [round(r[0], 1) for r in mc["dir_rms_crlb"]])
        print("sigma_eff fit", [round(x, 2) for x in mc.get("sigma_eff_fit", [])])

p3 = os.path.join(ROOT, "results", "exp3_map.json")
if os.path.exists(p3):
    rows = json.load(open(p3))
    print(f"\n=== map: {len(rows)} rows ===")
    import collections
    by = collections.defaultdict(dict)
    for r in rows:
        by[(r["path"], r["speed"], r["sigma_g"], r["tau_w"])][r["policy"]] = r["drift"]
    for k_, v_ in sorted(by.items()):
        if "never" in v_ and "analytic30" in v_:
            print(k_, f"never {v_['never']:.2f}  always45 {v_.get('always45', float('nan')):.2f}  analytic30 {v_['analytic30']:.2f}  "
                      f"reduction analytic {100 * (1 - v_['analytic30'] / max(v_['never'], 1e-6)):+.0f} %")

for p in sorted(glob.glob(os.path.join(ROOT, "results", "motifs_*.json"))):
    m = json.load(open(p))
    print(f"\n=== motifs {m['name']} === mean A {m['mean_A_deg']:.1f} deg, probing {m['frac_probing']:.2f}, onsets {m['n_onsets']}")
    print(" A vs hazard", [None if x is None else round(x, 1) for x in m["A_vs_haz"]])
    print(" A vs dist to turn", [None if x is None else round(x, 1) for x in m["A_vs_turn"]])
    print(" A vs time since turn", [None if x is None else round(x, 1) for x in m["A_vs_since"]])
    print(" ETA around onset", [None if x is None else round(x, 1) for x in m["eta"]])

for p in sorted(glob.glob(os.path.join(ROOT, "results", "rl", "*", "train_log.json"))):
    L = json.load(open(p)); tag = os.path.basename(os.path.dirname(p))
    last = L[-1]
    ev = [r for r in L if "eval_drift" in r]
    print(f"\nRL {tag}: epochs {len(L)}  last ret {last['ret']:.1f} drift {last['drift']:.3f} lam {last['lam']:.2f} yaw {last['yaw_dev']:.1f}"
          + (f"  last eval drift {ev[-1]['eval_drift']:.3f} yaw {ev[-1]['eval_yaw_dev']:.1f} path {ev[-1]['eval_path_rms']:.3f}" if ev else ""))
