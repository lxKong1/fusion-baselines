"""Optional policy class: CPQ learns two bounded action-space corrections to a frozen behavior mean."""
from copy import deepcopy
import math

import torch
import torch.nn.functional as F
from torch.distributions import Normal
from torch import nn

from .cpq_core import LOG_STD_MAX, LOG_STD_MIN, SquashedGaussianMLPActor


class LocalActor(SquashedGaussianMLPActor):
    def __init__(self, behavior, hidden_sizes, radius):
        if len(radius) != 2 or not all(math.isfinite(v) and 0 < v <= 2 for v in radius):
            raise ValueError("two positive radii <= full action range required")
        super().__init__(35, 2, hidden_sizes, nn.ReLU)
        self.load_state_dict(behavior.state_dict())
        self.anchor = deepcopy(behavior).eval().requires_grad_(False)
        self.register_buffer("radius", torch.tensor(radius, dtype=torch.float32))
        with torch.no_grad():
            self.mu_layer.weight.zero_()
            self.mu_layer.bias.zero_()
            self.log_std_layer.weight.zero_()
            self.log_std_layer.bias.fill_(-.5)

    def from_latent(self, states, z, with_scale=False):
        with torch.no_grad():
            base = self.anchor.mu_layer(self.anchor.net(states)).tanh()
            # Use finite interior endpoints, including for the log Jacobian.
            base = base.clamp(-1 + 1e-6, 1 - 1e-6)
        u = z.tanh()
        width = torch.where(u >= 0, torch.minimum(self.radius, 1 - base),
                            torch.minimum(self.radius, 1 + base))
        a = base + width * u
        return (a, width) if with_scale else a

    def forward(self, obs, deterministic=False, with_logprob=True, with_distribution=False):
        h = self.net(obs)
        mu = self.mu_layer(h)
        dist = Normal(mu, self.log_std_layer(h).clamp(LOG_STD_MIN, LOG_STD_MAX).exp())
        z = mu if deterministic else dist.rsample()
        a, width = self.from_latent(obs, z, True)
        logp = None
        if with_logprob:
            logp = (dist.log_prob(z) - width.log()
                    - 2 * (math.log(2.) - z - F.softplus(-2*z))).sum(-1)
        return (a, logp, dist) if with_distribution else (a, logp)


def physical_action(actor, states, z):
    return actor.from_latent(states, z) if isinstance(actor, LocalActor) else z.tanh()
