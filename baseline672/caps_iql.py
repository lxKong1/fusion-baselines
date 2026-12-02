"""CAPS-IQL for state35 and a terminal binary cost. See the repository README."""
import math

import numpy as np
import torch
from torch import nn

from .offline_control import (TwinQ, advantage_weight, expectile, fit, mlp, online_state,
                              optimize, parser, polyak, read_checkpoint, target)


NAME = "caps-iql"
REVISION = "f578c22d1ef43e5cfd400779bac9becb98b33733"


class CAPS(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        if heads < 2:
            raise ValueError("CAPS needs a reward head and a cost head")
        self.heads = heads
        self.actor = mlp([35, width, width, 2 * heads])
        # The second Q maximizes NEGATIVE cost, like the released IQL trainer.
        self.q = nn.ModuleList([TwinQ(width), TwinQ(width)])
        self.fixed_q = nn.ModuleList(target(q) for q in self.q)
        self.v = nn.ModuleList(mlp([35, width, width, 1]) for _ in self.q)

    def actions(self, s):
        return self.actor(s).reshape(-1, self.heads, 2).tanh()


def head_weights(reward_adv, neg_cost_adv, heads, beta):
    """Columns: pure reward, intermediate reward/cost mixtures, pure negative cost."""
    wr, wc = (advantage_weight(adv, beta) for adv in (reward_adv, neg_cost_adv))
    columns = [wr]
    columns.extend(wr + (2.0 * j / (heads - 1)) * wc for j in range(1, heads - 1))
    return torch.stack(columns + [wc], dim=-1)


def critic_targets(reward, cost, terminal, next_r, next_neg_cost, gamma, reward_scale):
    """Return and NEGATIVE incident cost; only true terminals stop these backups."""
    discount = gamma * (1. - terminal)
    return reward_scale * reward + discount * next_r, -cost + discount * next_neg_cost


def factory(args, replay, episodes):
    if not math.isfinite(args.cost_limit) or not 0 <= args.cost_limit <= 1:
        raise ValueError("cost limit must be in [0,1] raw episode-cost units")
    net = CAPS(args.hidden_dim, args.heads).to(args.device)
    cfg = dict(width=args.hidden_dim, heads=args.heads, gamma=args.gamma, budget=args.cost_limit,
               horizon=1000, reward_scale=0.1, cost_scale=1., expectile=0.5,
               beta=3., lr=3e-4, ema=0.005, actor_lr_period=1000000)
    if getattr(args, "normalize_states", False):
        from .cpq_support import standardize_replay
        cfg["normalization"] = standardize_replay(replay)
    ao, qo, vo = (torch.optim.Adam(m.parameters(), lr=cfg["lr"]) for m in (net.actor, net.q, net.v))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(ao, cfg["actor_lr_period"])

    def update(batch):
        s, ns, a, r, cost, term = batch
        with torch.no_grad():
            next_values = [v(ns).squeeze(-1) for v in net.v]
            q_refs = [q(s, a).min(0).values for q in net.fixed_q]
        advantages = [ref - v(s).squeeze(-1) for ref, v in zip(q_refs, net.v)]
        weights = head_weights(*advantages, heads=net.heads, beta=cfg["beta"])
        vloss = sum(expectile(x, cfg["expectile"]) for x in advantages)
        optimize(vo, vloss)
        losses = []
        ys = critic_targets(r, cost, term, *next_values, cfg["gamma"], cfg["reward_scale"])
        for q, y in zip(net.q, ys):
            losses.append((q(s, a) - y.unsqueeze(0)).square().mean())
        optimize(qo, sum(losses))
        # Unit-variance Gaussian log likelihood, up to its constant; inference uses head means.
        nll = 0.5 * (net.actions(s) - a[:, None, :]).square().sum(-1)
        actor_loss = (weights * nll).mean()
        optimize(ao, actor_loss)
        schedule.step()
        polyak(net.q, net.fixed_q, cfg["ema"])
        return dict(q_reward=losses[0].detach(), q_neg_cost=losses[1].detach(),
                    value_loss=vloss.detach(), actor_loss=actor_loss.detach())

    return net, update, cfg


def discounted_budget(remaining, gamma, steps_left):
    """Upstream rollout_switch's finite-horizon conversion, in raw binary cost units."""
    if not math.isfinite(remaining) or not 0 < gamma < 1 or steps_left < 1:
        raise ValueError("invalid episode budget, discount or remaining horizon")
    return max(remaining, 0.) * -math.expm1(steps_left * math.log(gamma)) / ((1. - gamma) * steps_left)


def choose_head(rewards, costs, limit):
    """Choose best reward below the cost ceiling; otherwise lowest cost. Tie: first index."""
    eligible = costs < limit  # strict inequality in the authors' rollout code
    if eligible.any():
        return int(rewards.masked_fill(~eligible, -torch.inf).argmax()), False
    return int(costs.argmin()), True


class Policy:
    def __init__(self, net, cfg, device):
        self.net, self.gamma, self.device = net.eval(), cfg["gamma"], device
        stats = cfg.get("normalization")
        self.stats = (tuple(torch.as_tensor(stats[k], dtype=torch.float32, device=device)
                            for k in ("mean", "scale")) if stats is not None else None)
        self.configure(cfg["horizon"], cfg["budget"])

    def configure(self, horizon, budget=None):
        if horizon < 1 or (budget is not None and not 0 <= budget <= 1):
            raise ValueError("expected positive horizon and episode budget in [0,1]")
        self.horizon = horizon
        if budget is not None:
            self.budget = float(budget)
        self.reset()

    def reset(self):
        self.spent, self.steps, self.fallback = 0., 0, 0
        self.counts = [0] * self.net.heads

    @torch.no_grad()
    def act(self, obs):
        s = online_state(obs, self.device)
        if self.stats is not None:
            s = (s - self.stats[0]) / self.stats[1]
        a = self.net.actions(s)[0]
        repeated = s.expand(len(a), -1)
        reward = self.net.q[0](repeated, a).min(0).values
        cost = -self.net.q[1](repeated, a).min(0).values
        limit = discounted_budget(self.budget - self.spent, self.gamma, self.horizon - self.steps)
        idx, fallback = choose_head(reward, cost, limit)
        self.counts[idx] += 1
        self.fallback += int(fallback)
        return a[idx].cpu().numpy()

    def observe(self, action, reward, cost):
        if cost not in (0., 1.):
            raise ValueError("CAPS expects the raw binary collision/off-road event, not shaped cost")
        self.spent += cost
        self.steps += 1

    def episode_metrics(self):
        return dict(raw_budget=self.budget, head_counts=self.counts[:],
                    head_fractions=(np.asarray(self.counts) / max(1, self.steps)).tolist(),
                    fallback_steps=self.fallback, fallback_rate=self.fallback / max(1, self.steps))


def load_policy(checkpoint, device="cpu"):
    obj = read_checkpoint(checkpoint, NAME, device)
    cfg = obj["config"]
    net = CAPS(cfg["width"], cfg["heads"]).to(device)
    net.load_state_dict(obj["weights"], strict=True)
    return Policy(net, cfg, device)


def main():
    p = parser(NAME, 512)
    p.add_argument("--normalize-states", action="store_true",
                   help="fit offline state statistics once and apply also during driving")
    p.add_argument("--heads", type=int, default=2, help="reward, optional mixed heads, negative-cost")
    p.add_argument("--cost-limit", type=float, default=0.05, help="deployment budget, not training labels")
    fit(p.parse_args(), NAME, REVISION, factory)


if __name__ == "__main__":
    main()
