"""Train a SAC-Lagrangian probe policy.

Examples
  python -u experiments/train_rl.py --tag res_b03_s0 --mode residual --budget 0.3 --seed 0
  python -u experiments/train_rl.py --tag abs_b03_s0 --mode absolute --budget 0.3 --seed 0
  python -u experiments/train_rl.py --tag res_meanonly_b03_s0 --obs mean_only --budget 0.3
"""
import sys, os, json, argparse, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from probe.env import ProbeEnv
from probe.baselines import AnalyticRule
from probe.rl.sac import SACLag, train

p = argparse.ArgumentParser()
p.add_argument("--tag", required=True)
p.add_argument("--mode", default="residual", choices=["residual", "absolute"])
p.add_argument("--obs", default="full", choices=["full", "mean_only", "no_hazard", "no_rule"])
p.add_argument("--budget", type=float, default=None, help="drift budget per episode (m); None = unconstrained")
p.add_argument("--lam", type=float, default=0.0, help="initial multiplier")
p.add_argument("--lam-lr", type=float, default=0.05)
p.add_argument("--rule-lam", type=float, default=30.0, help="lambda of the analytic rule used as the residual base")
p.add_argument("--epochs", type=int, default=50)
p.add_argument("--N", type=int, default=48)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--updates", type=int, default=8)
p.add_argument("--hidden", type=int, default=128)
p.add_argument("--gamma", type=float, default=0.98)
p.add_argument("--c_t", type=float, default=1.0)
p.add_argument("--k_cal", type=float, default=0.1)
args = p.parse_args()

outdir = os.path.join(os.path.dirname(__file__), "..", "results", "rl", args.tag)
os.makedirs(outdir, exist_ok=True)
json.dump(vars(args), open(os.path.join(outdir, "args.json"), "w"), indent=1)

rule = AnalyticRule(lam=args.rule_lam) if args.mode == "residual" else None
env = ProbeEnv(args.N, seed=args.seed, rule=rule, action_mode=args.mode, obs_mode=args.obs,
               weights=dict(c_t=args.c_t))
eval_env = ProbeEnv(32, seed=10_000 + args.seed, rule=rule, action_mode=args.mode, obs_mode=args.obs,
                    weights=dict(c_t=args.c_t))
agent = SACLag(env.obs_dim, env.act_dim, hidden=args.hidden, gamma=args.gamma, lam=args.lam, lam_lr=args.lam_lr,
               budget=args.budget, seed=args.seed)
t0 = time.time()
train(env, agent, args.epochs, outdir, updates_per_step=args.updates, eval_env=eval_env, eval_every=5, seed=args.seed)
print("done in", time.time() - t0, "s")
