"""Deterministic BCRL evaluation in the existing Python 3.8 MetaDrive environment."""
import json

import numpy as np

from .data import MANIFEST_SHA256


def initial_budget(raw_limit, horizon):
    # Use the published utils.evaluate conversion, not the CAPS finite-sum formula.
    if not 0 <= raw_limit <= 1 or horizon < 1:
        raise ValueError("Expected a raw episode limit in [0,1] and a positive horizon")
    return raw_limit / ((1. - .99) * horizon)


def switch_budget(remaining, scale, cap):
    return np.clip(np.asarray(remaining, dtype=np.float32) / np.float32(scale), 1., cap)


class Policy:
    def __init__(self, arrays):
        self.w = arrays
        self.meta = json.loads(str(arrays["metadata"]))
        m = self.meta
        if (m["algorithm"] != "bcrl-det" or m["manifest"] != MANIFEST_SHA256 or
                m["gamma"] != .99 or not (m["cost_scale"] > 0 and m["max_budget"] >= 1)):
            raise ValueError("Not an offline672 deterministic BCRL checkpoint")
        self.budget = m["raw_budget"]
        self.configure(1000)

    def configure(self, horizon, budget=None):
        if budget is not None:
            self.budget = budget
        self.initial = initial_budget(self.budget, horizon)
        self.reset()

    def reset(self):
        self.remaining = self.initial
        self.steps = self.safe_steps = self.switches = 0
        self.last_safe = None
        self.cost_sum = self.cost_max = 0.

    def _dense(self, x, name):
        # einsum avoids starting a BLAS thread pool for each single-car step.
        return np.einsum("bi,ij->bj", x, self.w[name + "/kernel"]) + self.w[name + "/bias"]

    def _means(self, x, branch):
        prefix = "actor/GaussianPolicy_%d/" % branch
        for i in range(2):
            x = np.maximum(0, self._dense(x, prefix + "MLP_0/Dense_%d" % i))
        return np.tanh(self._dense(x, prefix + "Dense_0"))

    def _cost(self, x):
        for i in range(2):
            x = self._dense(x, "value/MLP_0/Dense_%d" % i)
            prefix = "value/MLP_0/LayerNorm_%d/" % i
            mu = x.mean(-1, keepdims=True)
            var = np.maximum(0, (x*x).mean(-1, keepdims=True) - mu*mu)
            x = (x - mu) / np.sqrt(var + 1e-6)
            x = np.maximum(0, x * self.w[prefix + "scale"] + self.w[prefix + "bias"])
        return np.abs(self._dense(x, "value/MLP_0/Dense_2"))

    def predict(self, states, budgets):
        states = np.asarray(states, dtype=np.float32)
        if states.ndim != 2 or states.shape[1] != 35 or not np.isfinite(states).all():
            raise ValueError("Expected finite current state35 observations")
        z = (states - self.w["mean"]) / self.w["std"]
        limit = switch_budget(budgets, self.meta["cost_scale"], self.meta["max_budget"])
        limit = np.broadcast_to(limit, (len(z), 1)).astype(np.float32, copy=False)
        task = self._means(np.concatenate((z, limit), axis=1), 0)
        safe = self._means(z, 1)
        cost = self._cost(z)
        use_safe = cost >= limit  # author uses strict > for the reward policy
        return np.where(use_safe, safe, task), task, safe, cost, use_safe

    def verify(self):
        # Reference values come from the original Flax actor, V_cost and IQL.get_action.
        w = self.w
        values = self.predict(w["probe_states"], w["probe_budgets"])
        errors = {}
        for name, actual in zip(("actions", "task", "safe", "costs"), values):
            expected = w["probe_" + name].reshape(actual.shape)
            np.testing.assert_allclose(actual, expected, atol=3e-5, rtol=1e-5, equal_nan=False)
            errors[name] = float(np.max(np.abs(actual - expected)))
        limit = switch_budget(w["probe_budgets"], self.meta["cost_scale"], self.meta["max_budget"])
        np.testing.assert_array_equal(values[-1], w["probe_costs"][:, None] >= limit)
        return errors

    def act(self, obs):
        chosen, _, _, cost, use_safe = self.predict(np.asarray(obs["state"])[None], self.remaining)
        safe = bool(use_safe[0, 0])
        self.safe_steps += int(safe)
        self.switches += int(self.last_safe is not None and self.last_safe != safe)
        self.last_safe = safe
        self.steps += 1
        self.cost_sum += float(cost[0, 0])
        self.cost_max = max(self.cost_max, float(cost[0, 0]))
        return chosen[0]

    def observe(self, action, reward, cost):
        if cost not in (0., 1.):
            raise ValueError("BCRL expects the raw first-event cost")
        self.remaining = min(self.initial, max(0., (self.remaining - cost) / .99))

    def episode_metrics(self):
        m = self.meta
        return dict(raw_budget=self.budget,
                    initial_threshold=float(switch_budget(self.initial, m["cost_scale"], m["max_budget"])),
                    task_steps=self.steps - self.safe_steps, safe_steps=self.safe_steps,
                    switches=self.switches, safe_fraction=self.safe_steps / max(1, self.steps),
                    mean_vc=self.cost_sum / max(1, self.steps), max_vc=self.cost_max)


def load_policy(checkpoint, device="cpu"):
    if str(device) != "cpu":
        raise ValueError("The NumPy BCRL MetaDrive bridge uses --device cpu")
    with np.load(checkpoint, allow_pickle=False) as f:
        policy = Policy(dict(f))
    policy.verify()
    return policy
