"""Soft actor-critic with a Lagrangian constraint (RCPO style) for the
vectorised ProbeEnv. The buffer stores reward and cost separately; the
critic target uses r - lambda * c with the current multiplier, and lambda is
updated by dual ascent on the mean episode cost against a budget delta.
"""
import os, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(max(1, int(os.environ.get("PROBE_TORCH_THREADS", "2"))))


class ReplayBuffer:
    def __init__(self, obs_dim, act_dim, size):
        self.o = np.zeros((size, obs_dim), np.float32)
        self.a = np.zeros((size, act_dim), np.float32)
        self.r = np.zeros(size, np.float32)
        self.c = np.zeros(size, np.float32)
        self.o2 = np.zeros((size, obs_dim), np.float32)
        self.d = np.zeros(size, np.float32)
        self.size, self.ptr, self.n = size, 0, 0

    def add(self, o, a, r, c, o2, d):
        m = o.shape[0]
        idx = (self.ptr + np.arange(m)) % self.size
        self.o[idx], self.a[idx], self.r[idx], self.c[idx], self.o2[idx], self.d[idx] = o, a, r, c, o2, d
        self.ptr = (self.ptr + m) % self.size
        self.n = min(self.n + m, self.size)

    def sample(self, bs, rng):
        idx = rng.integers(0, self.n, bs)
        f = lambda x: torch.as_tensor(x[idx])
        return f(self.o), f(self.a), f(self.r), f(self.c), f(self.o2), f(self.d)


def mlp(i, o, h=128, n=2):
    layers, d = [], i
    for _ in range(n):
        layers += [nn.Linear(d, h), nn.SiLU()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, h=128):
        super().__init__()
        self.net = mlp(obs_dim, 2 * act_dim, h)
        self.act_dim = act_dim

    def forward(self, o, deterministic=False, with_logp=True):
        mu, log_std = self.net(o).chunk(2, dim=-1)
        log_std = torch.clamp(log_std, -5.0, 1.0)
        std = log_std.exp()
        u = mu if deterministic else mu + std * torch.randn_like(mu)
        a = torch.tanh(u)
        if not with_logp:
            return a, None
        logp = (-0.5 * ((u - mu) / std) ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(-1)
        logp -= (2 * (np.log(2) - u - F.softplus(-2 * u))).sum(-1)
        return a, logp


class SACLag:
    def __init__(self, obs_dim, act_dim, hidden=128, lr=3e-4, gamma=0.98, tau=0.005, alpha=0.1, auto_alpha=True,
                 lam=0.0, lam_lr=0.05, budget=None, lam_max=50.0, seed=0):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.actor = Actor(obs_dim, act_dim, hidden)
        self.q1, self.q2 = mlp(obs_dim + act_dim, 1, hidden), mlp(obs_dim + act_dim, 1, hidden)
        self.q1t, self.q2t = mlp(obs_dim + act_dim, 1, hidden), mlp(obs_dim + act_dim, 1, hidden)
        self.q1t.load_state_dict(self.q1.state_dict()); self.q2t.load_state_dict(self.q2.state_dict())
        self.pi_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.q_opt = torch.optim.Adam(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)
        self.log_alpha = torch.tensor(np.log(alpha), requires_grad=True)
        self.a_opt = torch.optim.Adam([self.log_alpha], lr=lr)
        self.auto_alpha, self.target_ent = auto_alpha, -float(act_dim)
        self.gamma, self.tau = gamma, tau
        self.lam, self.lam_lr, self.budget, self.lam_max = float(lam), lam_lr, budget, lam_max
        self.act_dim = act_dim
        self.n_updates = 0

    @property
    def alpha(self):
        return self.log_alpha.exp().item()

    def act(self, obs, deterministic=False):
        with torch.no_grad():
            a, _ = self.actor(torch.as_tensor(obs, dtype=torch.float32), deterministic, with_logp=False)
        return a.numpy()

    def update(self, buf, bs=256):
        o, a, r, c, o2, d = buf.sample(bs, self.rng)
        rl = r - self.lam * c
        with torch.no_grad():
            a2, logp2 = self.actor(o2)
            qt = torch.min(self.q1t(torch.cat([o2, a2], -1)), self.q2t(torch.cat([o2, a2], -1))).squeeze(-1)
            y = rl + self.gamma * (1 - d) * (qt - self.alpha * logp2)
        oa = torch.cat([o, a], -1)
        q1, q2 = self.q1(oa).squeeze(-1), self.q2(oa).squeeze(-1)
        q_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        self.q_opt.zero_grad(); q_loss.backward(); self.q_opt.step()
        an, logp = self.actor(o)
        oan = torch.cat([o, an], -1)
        q_pi = torch.min(self.q1(oan), self.q2(oan)).squeeze(-1)
        pi_loss = (self.alpha * logp - q_pi).mean()
        self.pi_opt.zero_grad(); pi_loss.backward(); self.pi_opt.step()
        if self.auto_alpha:
            a_loss = -(self.log_alpha * (logp.detach() + self.target_ent)).mean()
            self.a_opt.zero_grad(); a_loss.backward(); self.a_opt.step()
        with torch.no_grad():
            for p, pt in zip(list(self.q1.parameters()) + list(self.q2.parameters()),
                             list(self.q1t.parameters()) + list(self.q2t.parameters())):
                pt.mul_(1 - self.tau).add_(self.tau * p)
        self.n_updates += 1
        return dict(q_loss=q_loss.item(), pi_loss=pi_loss.item())

    def dual_update(self, mean_episode_cost):
        if self.budget is None:
            return self.lam
        self.lam = float(np.clip(self.lam + self.lam_lr * (mean_episode_cost - self.budget), 0.0, self.lam_max))
        return self.lam

    def save(self, path):
        torch.save(dict(actor=self.actor.state_dict(), q1=self.q1.state_dict(), q2=self.q2.state_dict(),
                        log_alpha=self.log_alpha.detach(), lam=self.lam), path)

    def load(self, path):
        d = torch.load(path, map_location="cpu")
        self.actor.load_state_dict(d["actor"]); self.q1.load_state_dict(d["q1"]); self.q2.load_state_dict(d["q2"])
        self.log_alpha = torch.tensor(float(d["log_alpha"]), requires_grad=True)
        self.lam = d.get("lam", 0.0)


def run_episode(env, policy_fn, buf=None, agent=None):
    """Roll one fixed-length episode on all envs. policy_fn(obs) -> action."""
    obs = env.reset()
    ret = np.zeros(env.N); cost = np.zeros(env.N)
    done = False
    while not done:
        a = policy_fn(obs)
        obs2, r, c, done, info = env.step(a)
        if buf is not None:
            buf.add(obs.astype(np.float32), a.astype(np.float32), r.astype(np.float32), c.astype(np.float32),
                    obs2.astype(np.float32), np.full(env.N, float(done), np.float32))
        ret += r; cost += c
        obs = obs2
    return ret, cost, info["episode"]


def train(env, agent, epochs, outdir, updates_per_step=8, bs=256, warmup_epochs=1, eval_env=None, eval_every=5,
          log_name="train_log.json", seed=0):
    os.makedirs(outdir, exist_ok=True)
    buf = ReplayBuffer(env.obs_dim, env.act_dim, size=min(400_000, epochs * env.n_steps * env.N + 1000))
    rng = np.random.default_rng(seed)
    log = []
    t0 = time.time()
    for ep in range(epochs):
        if ep < warmup_epochs:
            pol = lambda o: rng.uniform(-1, 1, size=(env.N, env.act_dim)) * 0.5
        else:
            pol = lambda o: agent.act(o)
        obs = env.reset()
        done = False
        ret = np.zeros(env.N); cst = np.zeros(env.N)
        stats = {}
        while not done:
            a = pol(obs)
            obs2, r, c, done, info = env.step(a)
            buf.add(obs.astype(np.float32), a.astype(np.float32), r.astype(np.float32), c.astype(np.float32),
                    obs2.astype(np.float32), np.full(env.N, float(done), np.float32))
            ret += r; cst += c
            obs = obs2
            if buf.n >= bs and ep >= warmup_epochs:
                for _ in range(updates_per_step):
                    stats = agent.update(buf, bs)
        em = info["episode"]
        lam = agent.dual_update(float(np.mean(cst)))
        rec = dict(epoch=ep, ret=float(np.mean(ret)), cost=float(np.mean(cst)), lam=lam, alpha=agent.alpha,
                   yaw_dev=float(np.mean(em["yaw_dev_rms_deg"])), path_rms=float(np.mean(em["path_rms"])),
                   drift=float(np.mean(em["drift_total"])), frac_probing=float(np.mean(em["frac_probing"])),
                   dv_rms=float(np.mean(em["dv_rms"])), w_err=float(np.mean(em["w_err_mean"])),
                   wall=time.time() - t0, **{k: float(v) for k, v in stats.items()})
        if eval_env is not None and (ep % eval_every == 0 or ep == epochs - 1):
            r_e, c_e, em_e = run_episode(eval_env, lambda o: agent.act(o, deterministic=True))
            rec.update(eval_ret=float(np.mean(r_e)), eval_cost=float(np.mean(c_e)),
                       eval_yaw_dev=float(np.mean(em_e["yaw_dev_rms_deg"])), eval_path_rms=float(np.mean(em_e["path_rms"])),
                       eval_drift=float(np.mean(em_e["drift_total"])))
        log.append(rec)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
        json.dump(log, open(os.path.join(outdir, log_name), "w"), indent=0)
        agent.save(os.path.join(outdir, "agent.pt"))
    return log
