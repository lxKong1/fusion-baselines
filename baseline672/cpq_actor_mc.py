"""Monte Carlo estimators of CPQ's unchanged hard-gated reward objective."""
from contextlib import nullcontext

import torch
from torch.distributions import Normal

from .cpq_core import LOG_STD_MAX, LOG_STD_MIN
from .cpq_local_actor import physical_action


def score_loss(log_prob, gated_reward):
    if log_prob.shape != gated_reward.shape or log_prob.ndim != 2 or log_prob.shape[0] < 2:
        raise ValueError("expected [independent draws >=2, states]")
    # Other draws from this state are an action-independent baseline.
    values = gated_reward.detach()
    loo = (values.sum(0, keepdim=True) - values) / (len(values) - 1)
    return -((values - loo) * log_prob).mean()


def update_mc(model, states, draws, estimator, track=False, recorded=None):
    if estimator not in ("score", "pathwise") or draws < 2:
        raise ValueError("invalid multi-draw CPQ actor")
    score = estimator == "score"
    actor = model.actor
    hidden = actor.net(states)
    dist = Normal(actor.mu_layer(hidden), actor.log_std_layer(hidden).clamp(LOG_STD_MIN, LOG_STD_MAX).exp())
    z = dist.sample((draws,)) if score else dist.rsample((draws,))
    candidates = (physical_action(actor, states, z) * model.max_action).reshape(-1, model.action_dim)
    tiled = states.repeat(draws, 1)
    with torch.no_grad():
        qc = model.cost_critic.predict(tiled, candidates)[0]
        passes = qc.reshape(draws, len(states)) <= model.q_thres
    # Request only the Actor gradient; neither critic is stepped or accumulates grads.
    with torch.no_grad() if score else nullcontext():
        q = model.critic.predict(tiled, candidates)[0].reshape_as(passes)
        values = q * passes
    if score:
        # Fixed (detached) z: tanh Jacobian has no parameter derivative.
        loss = score_loss(dist.log_prob(z).sum(-1), values)
    else:
        loss = -values.mean()
    model.actor_optim.zero_grad(set_to_none=True)
    torch.autograd.backward(loss, inputs=tuple(p for p in actor.parameters() if p.requires_grad))
    model.actor_optim.step()
    out = {"loss/actor_loss": loss.item(), "masked_reward": values.detach().mean().item()}
    if track:
        out.update(actor_pass_n=passes.sum().item(), actor_draw_n=passes.numel(),
                   states_with_pass_rate=passes.any(0).float().mean().item())
    if recorded is not None:
        with torch.no_grad():
            det = physical_action(actor, states, dist.mean) * model.max_action
            for key, v in (("sample", qc), ("record", model.cost_critic.predict(states, recorded)[0]),
                           ("det", model.cost_critic.predict(states, det)[0])):
                out[key + "_qc_median"] = v.median().item()
                out[key + "_qc_p90"] = torch.quantile(v, .9).item()
                out[key + "_pass_n"] = (v <= model.q_thres).sum().item()
            out["det_action_mae"] = (det - recorded).abs().mean().item()
    return loss, out
