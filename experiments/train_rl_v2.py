"""Residual SAC on the reference-aware rule, with three changes that address why the first learner failed:

1. Paired-rollout (common-random-number) reward: a twin of every training flight is flown by the base
   rule on identical random draws, and the learner is rewarded for the difference
       r_t - r_t^twin - lam (c_t - c_t^twin).
   The twin's rewards depend only on the scenario, not on the learner's actions, so the optimal policy
   is unchanged while the scenario-to-scenario variance is removed.
2. Potential-based shaping with the rule's predicted dead-reckoning drift,
       Phi(s) = -kappa h_eff T_d^2 Var(s),   r' = r + gamma Phi(s') - Phi(s),  Phi(terminal) = 0,
   which gives immediate credit and leaves the optimal policy unchanged (Ng, Harada and Russell 1999).
3. A fixed drift penalty lam instead of dual ascent (the multiplier tracked episode noise before).

Usage: python -u experiments/train_rl_v2.py --tag v2_s0 --seed 0 [--no-pair] [--no-shape]
"""
import sys, os, json, argparse, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
from probe.env import ProbeEnv
from probe.tworole import ReferenceAwareRule, _rot
from probe.rl.sac import SACLag, ReplayBuffer, run_episode

p = argparse.ArgumentParser()
p.add_argument("--tag", required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--N", type=int, default=48)
p.add_argument("--lam", type=float, default=5.0)
p.add_argument("--kappa", type=float, default=2.0)
p.add_argument("--updates", type=int, default=8)
p.add_argument("--no-pair", action="store_true")
p.add_argument("--no-shape", action="store_true")
args = p.parse_args()
torch.set_num_threads(1)
ROOT = os.path.join(os.path.dirname(__file__), "..")
outdir = os.path.join(ROOT, "results", "rl", args.tag)
os.makedirs(outdir, exist_ok=True)
tuned = json.load(open(os.path.join(ROOT, "results", "tune_rule.json")))["best"]
cfg = dict(vars(args), rule_params=tuned, mode="residual_refaware", obs="full", hidden=128)
json.dump(cfg, open(os.path.join(outdir, "args.json"), "w"), indent=1)


def make_rule():
    return ReferenceAwareRule(**tuned)


def phi(env, rule):
    """Potential: minus the rule's predicted dead-reckoning drift variance (no probe), weighted by hazard."""
    est = env.sim.est
    k = np.maximum(np.abs(est.k).mean(axis=1), 0.05)
    P8 = np.einsum("ij,njk,lk->nil", rule.T, est.P, rule.T)
    course = env.last_out["course"]
    v_air_b = np.einsum("nji,nj->ni", _rot(course), est.v - est.w)
    theta = env.next_turn_angle()
    p_turn = np.clip(1.0 - env.sim.ref.dist_to_next_turn() / (env.speed * (rule.H + rule.T_d)), 0.0, 1.0)
    a0, b0, c0 = rule._abc(P8, course, k, v_air_b)
    a1, b1, c1 = rule._abc(P8, course + theta, k, v_air_b)
    var = (1 - p_turn) * (a0 + b0 + c0) + p_turn * (a1 + b1 + c1)
    valid = env.last_out["flow_valid"]
    h = env.hazard(env.last_out["squal"])
    h_eff = np.where(valid, rule.h0 + (1 - rule.h0) * h, 1.0)
    return -args.kappa * h_eff * rule.T_d ** 2 * var


env = ProbeEnv(args.N, seed=args.seed, rule=make_rule(), action_mode="residual")
twin = None if args.no_pair else ProbeEnv(args.N, seed=args.seed, rule=make_rule(), action_mode="rule")
eval_env = ProbeEnv(32, seed=10_000 + args.seed, rule=make_rule(), action_mode="residual")
agent = SACLag(env.obs_dim, env.act_dim, hidden=128, gamma=0.98, lam=0.0, budget=None, seed=args.seed)
buf = ReplayBuffer(env.obs_dim, env.act_dim, size=min(400_000, args.epochs * env.n_steps * env.N + 1000))
rng = np.random.default_rng(args.seed)
log = []
t0 = time.time()
for ep in range(args.epochs):
    obs = env.reset()
    if twin is not None:
        twin.reset()
    rule_e = env.rule
    ph = np.zeros(args.N) if args.no_shape else phi(env, rule_e)
    done = False
    R = np.zeros(args.N); Cc = np.zeros(args.N); Rt = np.zeros(args.N)
    while not done:
        a = rng.uniform(-1, 1, size=(args.N, env.act_dim)) * 0.5 if ep == 0 else agent.act(obs)
        obs2, r, c, done, info = env.step(a)
        rr = r - args.lam * c
        if twin is not None:
            _, r_t, c_t, _, info_t = twin.step(np.zeros((args.N, env.act_dim)))
            rr = rr - (r_t - args.lam * c_t)
            Rt += r_t - args.lam * c_t
        ph2 = np.zeros(args.N) if (args.no_shape or done) else phi(env, rule_e)
        rr = rr + 0.98 * ph2 - ph
        ph = ph2
        buf.add(obs.astype(np.float32), a.astype(np.float32), rr.astype(np.float32), np.zeros(args.N, np.float32),
                obs2.astype(np.float32), np.full(args.N, float(done), np.float32))
        R += r; Cc += c
        obs = obs2
        if ep >= 1 and buf.n >= 256:
            for _ in range(args.updates):
                agent.update(buf, 256)
    em = info["episode"]
    rec = dict(epoch=ep, ret=float(R.mean()), drift=float(em["drift_total"].mean()), yaw_dev=float(em["yaw_dev_rms_deg"].mean()),
               path_rms=float(em["path_rms"].mean()), alpha=agent.alpha, wall=time.time() - t0, lam=args.lam)
    if twin is not None:
        rec["twin_drift"] = float(info_t["episode"]["drift_total"].mean())
    if ep % 5 == 0 or ep == args.epochs - 1:
        r_e, c_e, em_e = run_episode(eval_env, lambda o: agent.act(o, deterministic=True))
        rec.update(eval_ret=float(r_e.mean()), eval_drift=float(em_e["drift_total"].mean()), eval_yaw_dev=float(em_e["yaw_dev_rms_deg"].mean()))
    log.append(rec)
    print(json.dumps({k_: (round(v_, 4) if isinstance(v_, float) else v_) for k_, v_ in rec.items()}), flush=True)
    json.dump(log, open(os.path.join(outdir, "train_log.json"), "w"), indent=0)
    agent.save(os.path.join(outdir, "agent.pt"))
print("done in", time.time() - t0, "s")
