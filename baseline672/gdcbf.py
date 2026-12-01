"""PyTorch adaptation of GDCBF's smooth MetaDrive variant for offline672."""
import math

import numpy as np
import torch
from torch import nn

from .offline_control import (TwinQ, advantage_weight, expectile, fit, mlp, online_state,
                              optimize, parser, polyak, read_checkpoint, target)


NAME = "gdcbf"
REVISION = "ead3712adcbc9123781b07e006704178d58753d9"


def signed_labels(raw_cost, scale):
    return torch.where(raw_cost == 1, torch.full_like(raw_cost, scale), -torch.ones_like(raw_cost))


def smooth_target(h, future_h, terminal, gamma):
    # On an actual final transition the signed event is the absorbing boundary.
    # A time limit alone is not a terminal and the dataset has its real final observation.
    continuing = (1 - gamma) * h + gamma * torch.maximum(h, future_h)
    return torch.where(terminal.bool(), h, continuing)


def reward_target(r, next_v, terminal, barrier, gamma, r_min):
    ordinary = r + gamma * (1. - terminal) * next_v
    return torch.where(barrier <= 0., ordinary, r_min / (1. - gamma) - barrier)


class DiffusionActor(nn.Module):
    def __init__(self, width, steps):
        super().__init__()
        if steps < 1:
            raise ValueError("need at least one diffusion step")
        self.steps = steps
        self.frequency = nn.Parameter(torch.randn(32) * 0.2)
        self.time_net = mlp([64, 128, 128], orthogonal=True)
        self.denoise = mlp([2 + 35 + 128, width, width, 2], orthogonal=True)
        # Discrete variance-preserving schedule, integrated on each of T equal intervals.
        j = torch.arange(1, steps + 1, dtype=torch.float64)
        alpha = (-0.1 / steps - 9.9 * (2 * j - 1) / (2 * steps ** 2)).exp().float()
        self.register_buffer("alpha", alpha)
        self.register_buffer("alpha_bar", alpha.cumprod(0))

    def forward(self, state, noisy_action, t):
        phase = (2 * math.pi) * t.to(state.dtype).unsqueeze(-1) * self.frequency
        code = self.time_net(torch.cat((phase.cos(), phase.sin()), dim=-1))
        return self.denoise(torch.cat((noisy_action, state, code), dim=-1))

    def training_loss(self, s, a, weights):
        t = torch.randint(self.steps, (len(s),), device=s.device)
        noise = torch.randn_like(a)
        ab = self.alpha_bar[t, None]
        corrupted = ab.sqrt() * a + (1. - ab).sqrt() * noise
        squared_error = (self(s, corrupted, t) - noise).square().sum(-1)
        return (weights * squared_error).mean()

    @torch.no_grad()
    def sample(self, s, generator, temperature=1., repeat_final=0):
        def noise():
            return torch.randn((len(s), 2), dtype=s.dtype, device=s.device, generator=generator)

        x = noise()
        # M from the authors' DDPM sampler: optional extra deterministic t=0 updates.
        for j in list(reversed(range(self.steps))) + [0] * repeat_final:
            t = torch.full((len(s),), j, dtype=torch.long, device=s.device)
            alpha, ab = self.alpha[j], self.alpha_bar[j]
            x = (x - (1 - alpha) / (1 - ab).sqrt() * self(s, x, t)) / alpha.sqrt()
            if j:
                x = x + temperature * (1 - alpha).sqrt() * noise()
            x = x.clamp(-1., 1.)
        return x


class GDCBF(nn.Module):
    def __init__(self, width, diffusion_steps):
        super().__init__()
        self.actor = DiffusionActor(width, diffusion_steps)
        self.qh, self.qr = (TwinQ(width, norm=True, orthogonal=True) for _ in range(2))
        self.fixed_h, self.fixed_r = target(self.qh), target(self.qr)
        self.vh, self.vr = (mlp([35, width, width, 1], orthogonal=True) for _ in range(2))
        self.register_buffer("center", torch.zeros(35))
        self.register_buffer("scale", torch.ones(35))

    def normalized(self, s):
        return (s - self.center) / self.scale


def factory(args, replay, episodes):
    if not math.isfinite(args.barrier_scale) or args.barrier_scale <= 0 or args.candidates < 1:
        raise ValueError("need positive finite barrier scale and positive candidate count")
    floor, beta = getattr(args, "std_floor", 1e-6), getattr(args, "adv_temperature", 3.)
    noise = getattr(args, "sampling_temperature", 1.)
    repeat = getattr(args, "repeat_final", 0)
    if not all(map(math.isfinite, (floor, beta, noise))) or floor <= 0 or beta <= 0 or noise < 0 or repeat < 0:
        raise ValueError("invalid standard deviation floor or temperature")
    net = GDCBF(args.hidden_dim, args.diffusion_steps).to(args.device)
    # Fit only on offline data; share one coordinate system for s, s' and live observations.
    current = replay.arrays[0]
    net.center.copy_(torch.as_tensor(current.mean(0, dtype=np.float64), device=args.device))
    net.scale.copy_(torch.as_tensor(current.std(0, dtype=np.float64).clip(floor), device=args.device))
    returns = [float(e["rewards"].sum(dtype=np.float64)) for e in episodes]
    spread = max(returns) - min(returns)
    if spread <= 0 or not math.isfinite(spread):
        raise ValueError("cannot normalize rewards: episode return range is degenerate")
    cfg = dict(width=args.hidden_dim, gamma=args.gamma, candidates=args.candidates,
               diffusion_steps=args.diffusion_steps, mode="smooth", barrier_scale=args.barrier_scale,
               reward_factor=1000. / spread, return_min=min(returns), return_max=max(returns),
               tau_h=0.15, tau_r=0.75, temperature=beta, r_min=-0.001, lr=3e-4,
               std_floor=floor, sampling_temperature=noise, repeat_final=repeat,
               actor_lr_period=3000000, ema=0.005)
    optimizers = {k: torch.optim.Adam(getattr(net, k).parameters(), lr=cfg["lr"])
                  for k in ("actor", "qh", "qr", "vh", "vr")}
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizers["actor"], cfg["actor_lr_period"])

    def update(batch):
        raw_s, raw_ns, a, r, raw_cost, term = batch
        s, ns = net.normalized(raw_s), net.normalized(raw_ns)
        h = signed_labels(raw_cost, cfg["barrier_scale"])
        with torch.no_grad():
            reference_h = net.fixed_h(s, a).max(0).values
        vh_loss = expectile(reference_h - net.vh(s).squeeze(-1), cfg["tau_h"])
        optimize(optimizers["vh"], vh_loss)
        with torch.no_grad():
            y_h = smooth_target(h, net.vh(ns).squeeze(-1), term, cfg["gamma"])
        qh_loss = (net.qh(s, a) - y_h.unsqueeze(0)).abs().mean()
        optimize(optimizers["qh"], qh_loss)
        polyak(net.qh, net.fixed_h, cfg["ema"])

        with torch.no_grad():
            reference_r = net.fixed_r(s, a).min(0).values
        vr_loss = expectile(reference_r - net.vr(s).squeeze(-1), cfg["tau_r"])
        optimize(optimizers["vr"], vr_loss)
        with torch.no_grad():
            # The official reward gate uses MIN online H, not the MAX target H used for driving.
            gate = net.qh(s, a).min(0).values
            y_r = reward_target(cfg["reward_factor"] * r, net.vr(ns).squeeze(-1), term,
                                gate, cfg["gamma"], cfg["r_min"])
        qr_loss = (net.qr(s, a) - y_r.unsqueeze(0)).square().mean()
        optimize(optimizers["qr"], qr_loss)
        polyak(net.qr, net.fixed_r, cfg["ema"])
        with torch.no_grad():
            adv = net.fixed_r(s, a).min(0).values - net.vr(s).squeeze(-1)
        actor_loss = net.actor.training_loss(s, a, advantage_weight(adv, cfg["temperature"]))
        optimize(optimizers["actor"], actor_loss)
        schedule.step()
        return dict(qh_loss=qh_loss.detach(), vh_loss=vh_loss.detach(), qr_loss=qr_loss.detach(),
                    vr_loss=vr_loss.detach(), actor_loss=actor_loss.detach(),
                    gate_safe_fraction=(gate <= 0).float().mean())

    return net, update, cfg


def choose_candidate(twin_scores):
    if twin_scores.ndim != 2 or twin_scores.shape[0] != 2 or not twin_scores.shape[1]:
        raise ValueError("expected two barrier scores per candidate")
    worst = twin_scores.max(0).values
    index = int(worst.argmin())
    return index, float(worst[index])


class Policy:
    def __init__(self, net, cfg, device, seed):
        self.net, self.device, self.n = net.eval(), device, cfg["candidates"]
        self.noise = cfg.get("sampling_temperature", 1.)
        self.repeat_final = cfg.get("repeat_final", 0)
        self.rng = torch.Generator(device=device)
        self.seed_episode(seed)
        self.reset()

    def seed_episode(self, seed):
        self.rng.manual_seed(seed)

    def reset(self):
        self.steps, self.feasible, self.score_sum = 0, 0, 0.

    @torch.no_grad()
    def act(self, obs):
        s = self.net.normalized(online_state(obs, self.device)).expand(self.n, -1)
        a = self.net.actor.sample(s, self.rng, self.noise, self.repeat_final)
        idx, score = choose_candidate(self.net.fixed_h(s, a))
        self.steps += 1
        self.feasible += int(score <= 0.)
        self.score_sum += score
        return a[idx].cpu().numpy()

    def observe(self, action, reward, cost):
        if cost not in (0., 1.):
            raise ValueError("expected raw binary cost during evaluation, not a signed barrier label")

    def episode_metrics(self):
        n = max(1, self.steps)
        return dict(candidates_per_step=self.n, sampling_temperature=self.noise, repeat_final=self.repeat_final,
                    feasible_candidate_rate=self.feasible / n,
                    selected_barrier_mean=self.score_sum / n)


def load_policy(checkpoint, device="cpu"):
    obj = read_checkpoint(checkpoint, NAME, device)
    cfg = obj["config"]
    net = GDCBF(cfg["width"], cfg["diffusion_steps"]).to(device)
    net.load_state_dict(obj["weights"], strict=True)
    return Policy(net, cfg, device, obj["seed"])


def main():
    p = parser(NAME, 256)
    p.add_argument("--barrier-scale", type=float, default=25., help="positive training label ONLY")
    p.add_argument("--candidates", type=int, default=16)
    p.add_argument("--diffusion-steps", type=int, default=5)
    p.add_argument("--std-floor", type=float, default=1e-6, help="offline coordinate scale floor")
    p.add_argument("--adv-temperature", type=float, default=3., help="reward advantage inverse temperature")
    p.add_argument("--sampling-temperature", type=float, default=1., help="intermediate DDPM noise multiplier")
    p.add_argument("--repeat-final", type=int, default=0, help="repeat the deterministic last denoising step M times")
    fit(p.parse_args(), NAME, REVISION, factory)


if __name__ == "__main__":
    main()
