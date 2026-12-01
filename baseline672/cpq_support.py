"""Optional CPQ preprocessing, fitted on offline training observations/actions only."""
import numpy as np
import torch
import torch.nn.functional as F


def latent_kl(vae, states, actions):
    """Deterministic mean KL per latent coordinate; no posterior samples for detection."""
    h = F.relu(vae.e2(F.relu(vae.e1(torch.cat((states, actions), 1)))))
    mu, logstd = vae.mean(h), vae.log_std(h).clamp(-4, 15)
    return .5 * (mu.square() + (2 * logstd).exp() - 1 - 2 * logstd).mean(-1)


def fit_support(model, replay, steps, quantile, seed, batch):
    if steps < 1 or not 0 < quantile < 1:
        raise ValueError("a frozen detector needs positive pretraining and an interior quantile")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 12823]))
    dev = torch.device(model.device)
    devices = [dev] if dev.type == "cuda" else []
    states, _, actions, *_ = replay.arrays
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed + 12823)
        if devices:
            with torch.cuda.device(dev):
                torch.cuda.manual_seed(seed + 12823)
        for _ in range(steps):
            ix = rng.integers(len(states), size=batch)
            loss, _ = model.vae_loss(torch.as_tensor(states[ix], device=dev),
                                     torch.as_tensor(actions[ix], device=dev))
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite VAE pretraining loss")
    model.vae.eval().requires_grad_(False)
    with torch.no_grad():
        scores = torch.cat([latent_kl(model.vae, torch.as_tensor(states[i:i+2048], device=dev),
                                      torch.as_tensor(actions[i:i+2048], device=dev)).cpu()
                            for i in range(0, len(states), 2048)])
        if not torch.isfinite(scores).all():
            raise FloatingPointError("nonfinite support calibration")
        threshold = torch.quantile(scores, quantile).item()
        # An independent control: uniform legal actions at the same logged states.
        idx = rng.integers(len(states), size=8192)
        other = rng.uniform(-1., 1., (len(idx), actions.shape[1])).astype(np.float32)
        uniform = latent_kl(model.vae, torch.as_tensor(states[idx], device=dev),
                            torch.as_tensor(other, device=dev))
        return threshold, dict(calibration_n=len(scores), threshold=threshold,
                               logged_ood_fraction=(scores > threshold).float().mean().item(),
                               uniform_ood_fraction=(uniform > threshold).float().mean().item(),
                               vae_last_loss=loss.item())


def standardize_replay(replay, mask_history=False):
    s, ns, *rest = replay.arrays
    mean = s.mean(0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(s.std(0, dtype=np.float64), .03).astype(np.float32)
    config = {"mean": mean.tolist(), "scale": scale.tolist()}
    mask = [4, 5, 6] if mask_history else []
    if mask:
        config["zero_after_norm"] = mask
    replay.arrays = (transform_states(s, mean, scale, mask), transform_states(ns, mean, scale, mask), *rest)
    return config


def transform_states(s, mean, scale, mask=()):
    scaled = (s - mean) / scale
    if mask:
        scaled[..., list(mask)] = 0.
    return scaled


def action_space_init_loss(actor, states, actions):
    """BC initialization only: regress the executed deterministic action, separately fit proposal spread."""
    h = actor.net(states)
    mu = actor.mu_layer(h)
    mean_loss = (mu.tanh() - actions).square().mean()
    logstd = actor.log_std_layer(h.detach()).clamp(-4., 2.)
    residual = actions.clamp(-.995, .995).atanh() - mu.detach()
    scale_loss = (.5 * (residual * (-logstd).exp()).square() + logstd).mean()
    return mean_loss + scale_loss


def terminal_probe(replay, device):
    """Logged last executed actions only; training-domain diagnostic, NEVER a loss or sampler."""
    states, _, acts, _, costs, terminals = replay.arrays
    mask = terminals.astype(bool)
    if not np.any(mask & (costs > 0)) or not np.any(mask & (costs == 0)):
        raise ValueError("terminal audit needs an incident and a successful endpoint")
    return tuple(torch.as_tensor(field[mask], device=device) for field in (states, acts, costs))


@torch.no_grad()
def read_terminal_probe(model, probe):
    states, actions, costs = probe
    values = model.cost_critic.predict(states, actions)[0]
    pos, neg = values[costs > 0], values[costs == 0]
    diff = pos[:, None] - neg[None, :]
    return dict(incident_qc_median=pos.median().item(), success_qc_median=neg.median().item(),
                terminal_auc=((diff > 0).float() + .5 * (diff == 0)).mean().item(),
                incident_reject=(pos > model.q_thres).float().mean().item(),
                success_reject=(neg > model.q_thres).float().mean().item())
