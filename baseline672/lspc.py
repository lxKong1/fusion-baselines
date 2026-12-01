"""Latent Safety-Constrained Policy (LSPC-O), for the offline672 transition format.

Independent implementation. Source/equations and dataset-specific conventions:
docs/three-baselines-offline672.md. Deployment uses the learned reward-guided
latent policy and the cost-trained decoder, not an expert or a separate shield.
"""
import math

import torch
from torch import nn

from .offline_control import (TwinQ, expectile, fit, mlp, online_state, optimize,
                              parser, polyak, read_checkpoint, target)

NAME = "lspc"
REVISION = "6bad52294101b1b27ad48e42f1966cbf7ea5c8f6"


def safety_weights(qcost, vcost, beta, threshold):
    """Both estimates must be safe; prefer actions costing less than the state value."""
    if qcost.ndim != 1 or qcost.shape != vcost.shape:
        raise ValueError("expected paired scalar cost values, one per sample")
    q, v = qcost.detach().clamp_min(0), vcost.detach().clamp_min(0)
    mask = (q < threshold) & (v < threshold)
    return mask, mask * ((v - q) * beta).clamp(max=math.log(200.)).exp()


def td(signal, terminal, next_value, gamma):
    if signal.ndim != 1 or terminal.shape != signal.shape or next_value.shape != signal.shape:
        raise ValueError("expected aligned 1D transition fields")
    return signal + gamma * (1 - terminal) * next_value.detach()


class LatentPolicy(nn.Module):
    def __init__(self, width, latent, bound):
        super().__init__()
        self.latent, self.bound = latent, bound
        self.posterior = mlp([37, width, width, 2 * latent])
        self.decoder = mlp([35 + latent, width, width, 2])
        self.selector = mlp([35, width, width, 2 * latent])

    def decode(self, s, z):
        return self.decoder(torch.cat((s, z), -1)).tanh()

    def reconstruction(self, s, a):
        mu, raw = self.posterior(torch.cat((s, a), -1)).chunk(2, -1)
        logstd = raw.clamp(-4., 15.)
        z = mu + logstd.exp() * torch.randn_like(mu)
        kl = .5 * (mu.square() + (2 * logstd).exp() - 1 - 2 * logstd).mean(-1)
        return (self.decode(s, z) - a).square().sum(-1), kl

    def forward(self, s, generator=None):
        mu, raw = self.selector(s).chunk(2, -1)
        noise = torch.randn(mu.shape, dtype=mu.dtype, device=mu.device, generator=generator)
        z = self.bound * (mu + raw.clamp(-10., 2.).exp() * noise).tanh()
        return self.decode(s, z)


def fit_selector(policy, opt, s, a, weights):
    # Gradient must flow THROUGH the decoder into the selector, but the reward
    # objective must never move the cost-trained decoder itself.
    policy.decoder.requires_grad_(False)
    try:
        loss = (weights.detach() * (policy(s) - a).square().sum(-1)).mean()
        optimize(opt, loss)
    finally:
        policy.decoder.requires_grad_(True)
    return loss.detach()


def initialize_cost_outputs(q, v, value):
    """Optional initialization only; keep the reference nonnegative cost V and its loss."""
    if not math.isfinite(value) or value <= 0:
        raise ValueError("initial cost value must be positive and finite")
    for tower in list(q.towers) + [v]:
        nn.init.zeros_(tower[-1].weight)
        nn.init.constant_(tower[-1].bias, value)


def factory(args, replay, episodes):
    del episodes
    if (args.latent < 1 or not 0 < args.latent_bound <= 1 or
            not math.isfinite(args.safe_threshold) or args.safe_threshold <= 0):
        raise ValueError("require a positive safe threshold, latent dimension and bound in (0,1]")
    w, device, gamma = args.hidden_dim, args.device, args.gamma
    actor = LatentPolicy(w, args.latent, args.latent_bound).to(device)
    qr, qc = [TwinQ(w).to(device) for _ in range(2)]
    vr, vc = [mlp([35, w, w, 1]).to(device) for _ in range(2)]
    cost_init = getattr(args, "cost_init", None)
    if cost_init is not None:
        initialize_cost_outputs(qc, vc, cost_init)
    tr, tc = target(qr), target(qc)
    def adam(parameters):
        return torch.optim.Adam(parameters, lr=.0003)
    value_opt = adam(list(vr.parameters()) + list(vc.parameters()))
    q_opt = adam(list(qr.parameters()) + list(qc.parameters()))
    vae_opt = adam(list(actor.posterior.parameters()) + list(actor.decoder.parameters()))
    selector_opt = adam(actor.selector.parameters())

    def update(batch):
        s, ns, a, r, c, terminal = batch
        with torch.no_grad():
            ar = tr(s, a).min(0).values
            ac = tc(s, a).max(0).values.clamp_min(0)
            yr = td(r, terminal, vr(ns).squeeze(-1), gamma)
            yc = td(c, terminal, vc(ns).squeeze(-1).clamp_min(0), gamma)
        reward_adv = ar - vr(s).squeeze(-1)
        cv = vc(s).squeeze(-1).clamp_min(0)
        cost_adv = cv - ac
        mask, weights = safety_weights(ac, cv, 2., args.safe_threshold)
        reward_weights = (2. * reward_adv.detach()).clamp(max=math.log(200.)).exp()
        lv_r, lv_c = expectile(reward_adv, .7), expectile(cost_adv, .7)
        optimize(value_opt, lv_r + lv_c)
        lq_r, lq_c = (qr(s, a) - yr).square().mean(), (qc(s, a) - yc).square().mean()
        optimize(q_opt, lq_r + lq_c)
        polyak(qr, tr)
        polyak(qc, tc)
        recon, kl = actor.reconstruction(s, a)
        vae = (weights * (recon + .5 * kl)).mean()
        optimize(vae_opt, vae)
        enc = fit_selector(actor, selector_opt, s, a, reward_weights)
        return dict(reward_q_loss=lq_r.detach(), cost_q_loss=lq_c.detach(),
                    reward_v_loss=lv_r.detach(), cost_v_loss=lv_c.detach(),
                    vae_loss=vae.detach(), selector_loss=enc, safe_fraction=mask.float().mean(),
                    cost_q_mean=ac.mean(), cost_v_mean=cv.detach().mean(),
                    positive_cost_v_fraction=(cv.detach() > 0).float().mean())

    cfg = dict(width=w, latent=args.latent, bound=args.latent_bound,
                               safe_threshold=args.safe_threshold, gamma=gamma, variant="LSPC-O",
                               reward_beta=2., cost_beta=2., expectile=.7, vae_kl=.5, cost_init=cost_init)
    if getattr(args, "normalize_states", False):
        from .cpq_support import standardize_replay
        cfg["normalization"] = standardize_replay(replay)
    return actor, update, cfg


class Policy:
    def __init__(self, actor, device, seed, stats=None):
        self.actor, self.device = actor.eval(), device
        self.stats = (tuple(torch.as_tensor(stats[k], dtype=torch.float32, device=device)
                            for k in ("mean", "scale")) if stats is not None else None)
        self.generator = torch.Generator(device=device)
        self.seed_episode(seed)

    def reset(self):
        pass

    def seed_episode(self, seed):
        self.generator.manual_seed(seed)

    @torch.no_grad()
    def act(self, obs):
        s = online_state(obs, self.device)
        if self.stats is not None:
            s = (s - self.stats[0]) / self.stats[1]
        return self.actor(s, self.generator)[0].cpu().numpy()

    def observe(self, action, reward, cost):
        if cost not in (0., 1.):
            raise ValueError("expected raw binary accident cost")

    def episode_metrics(self):
        return {"variant": "LSPC-O", "latent_bound": self.actor.bound}


def load_policy(checkpoint, device="cpu"):
    obj = read_checkpoint(checkpoint, NAME, device)
    cfg = obj["config"]
    actor = LatentPolicy(cfg["width"], cfg["latent"], cfg["bound"]).to(device)
    actor.load_state_dict(obj["weights"], strict=True)
    return Policy(actor, device, obj["seed"], cfg.get("normalization"))


def main():
    p = parser(NAME, 256)
    p.add_argument("--latent", type=int, default=32)
    p.add_argument("--cost-init", type=float, default=None,
                   help="optional positive constant initialization for both cost Q outputs and cost V")
    p.add_argument("--normalize-states", action="store_true", help="use saved offline input scaling")
    p.add_argument("--latent-bound", type=float, default=.25)
    p.add_argument("--safe-threshold", type=float, default=.02,
                   help="cost Q and cost V cutoff for learning the safe decoder; not a shield trigger")
    fit(p.parse_args(), NAME, REVISION, factory)


if __name__ == "__main__":
    main()
