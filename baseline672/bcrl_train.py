"""Run upstream deterministic BCRL on offline671. Requires the separate JAX env."""
import argparse
import csv
from functools import partial
import json
from pathlib import Path
import sys
import time

import numpy as np

from .data import VERSION, MANIFEST_SHA256, load_episodes, sha256


REVISION = "c4de5223bf6c2b237c47419bb736163019fc9f12"
# Author code after removing only the import that registers DSRL gym environments.
SOURCES = {
    "bcrl_det.py": "ba297155dd61f80d41daeb9fa944004887420f722beb8935018d17c94e419ae4",
    "networks.py": "3d5c86dcb69d70ede96964d7ef2c4b58b2094093c3a9bf1e31e748f45a8967e7",
    "utils.py": "97b68eddde6b87f54864169dd7ab0bcb7c336a4c1736da7fea326691410a85fe",
}


def upstream(path):
    root = path.resolve()
    for file, digest in SOURCES.items():
        if sha256(root / file) != digest:
            raise ValueError(f"Expected BCRL {REVISION} + registration patch: {file}")
    sys.path.insert(0, str(root))
    try:
        import bcrl_det as b
        for file in SOURCES:
            if Path(sys.modules[Path(file).stem].__file__).resolve() != root / file:
                raise RuntimeError(f"Unexpected import for {file}")
        return b
    finally:
        sys.path.pop(0)


class Dataset:
    """Same get_dataset contract as the author's DSRL input, including timeouts."""
    def __init__(self, episodes):
        self.episodes = episodes

    def get_dataset(self):
        def cat(name, index=slice(None)):
            return np.concatenate([e[name][index] for e in self.episodes])

        data = dict(observations=cat("states", slice(None, -1)),
                    next_observations=cat("states", slice(1, None)),
                    actions=cat("actions"), rewards=cat("rewards"), costs=cat("costs"),
                    terminals=cat("terminated"), timeouts=cat("truncated"))
        if not all(np.isfinite(x).all() for x in data.values()) or np.abs(data["actions"]).max() > 1.000001:
            raise ValueError("Non-finite transitions or invalid control range")
        return data


def export(b, cfg, state, mean, std, meta, raw, path):
    """Save only numerical arrays. Include reference actions for inference parity checks."""
    import jax
    import jax.numpy as jnp
    from flax.traverse_util import flatten_dict

    for branch in ("actor", "cost_critic", "cost_value", "critic", "value"):
        if int(getattr(state, branch).step) != meta["step"]:
            raise RuntimeError(f"Unexpected optimizer step: {branch}")
    params = flatten_dict(dict(actor=state.actor.params["params"],
                               value=state.cost_value.params["params"]), sep="/")
    # Mix regular states and first-event transitions. No changes to training samples.
    ix = np.r_[np.linspace(0, len(raw.costs)-1, 64, dtype=int), np.flatnonzero(raw.costs)]
    s = raw.observations[ix]
    budgets = jnp.resize(jnp.array([0., .05, .1, .5, 1.]), (len(ix), 1)) / 10.
    limit = jnp.clip(budgets / meta["cost_scale"], min=1, max=meta["max_budget"])
    z = (s - mean) / std
    task, safe = state.actor.apply_fn(state.actor.params, z, limit, temperature=1.)
    costs = state.cost_value.apply_fn(state.cost_value.params, z)
    action = jax.vmap(
        lambda x, budget: b.IQL.get_action(
            state, x, jax.random.PRNGKey(0), budget, temperature=0.,
            cost_normalizing_factor=meta["cost_scale"], config=cfg,
            obs_mean=mean, obs_std=std))(s, budgets)
    arrays = dict(params, mean=mean, std=std, probe_states=s, probe_budgets=budgets,
                  probe_costs=costs, probe_task=task.mean(), probe_safe=safe.mean(),
                  probe_actions=action)
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise FloatingPointError("Nonfinite weights or probe outputs")
    with path.open("xb") as f:
        np.savez(f, metadata=json.dumps(meta), **arrays)
    print("saved", path, flush=True)


def train(args):
    b = upstream(args.upstream)
    import jax
    from utils import normalize_dataset

    # bcrl_det.py's MetaDrive overrides. Only the run length, seed, data scales
    # and logging/IO are configured here; all five updates live in the original.
    cfg = b.IQLConfig(env_name="OfflineMetadrive-" + VERSION, use_wandb=False,
                      seed=args.seed, max_steps=args.steps, expectile=0.6,
                      cost_expectile=0.4, beta=8.0, normalize_cost_and_reward=args.normalize,
                      max_cost_to_learn=args.max_cost_to_learn,
                      eval_cost_thresholds=(args.cost_limit,))
    checkpoints = sorted(args.checkpoint_at + [args.steps])
    chunk = cfg.n_jitted_updates
    if (len(set(checkpoints)) != len(checkpoints) or checkpoints[-1] != args.steps or
            any(i < 1 or i % chunk for i in checkpoints + [args.log_every])):
        raise ValueError("Require distinct positive checkpoints and log interval in multiples of 10")
    if not 0 <= args.cost_limit <= 1 or args.seed < 0:
        raise ValueError("Expected raw cost limit in [0,1] and a nonnegative seed")
    eps = load_episodes(args.data)
    raw = b.get_dataset(Dataset(eps), cfg.data_size)
    data, r_scale, c_scale, mean, std = normalize_dataset(raw, cfg.normalize_cost_and_reward,
                                                        cfg.normalize_state)
    cap = (float(data.costs.max()) / (1 - cfg.cost_discount) if cfg.max_cost_to_learn is None
           else cfg.max_cost_to_learn / c_scale)
    if not np.isfinite(cap) or cap < 1:
        raise ValueError("Upper budget must be finite and >= the upstream floor of 1")
    cfg.max_cost_to_learn = float(cap)
    meta = dict(algorithm="bcrl-det", dataset=VERSION, revision=REVISION, manifest=MANIFEST_SHA256,
                episodes=len(eps), transitions=len(raw.actions), positives=int(raw.costs.sum()),
                terminals=int(raw.dones.sum()), timeouts=int(raw.truncations.sum()),
                seed=args.seed, planned_steps=args.steps, batch_size=cfg.batch_size,
                reward_scale=float(r_scale), cost_scale=float(c_scale), max_budget=float(cap),
                raw_budget=args.cost_limit, normalized=args.normalize, gamma=cfg.cost_discount)
    print(json.dumps(meta), flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(cfg.model_dump_json(indent=2))
    key, init_key = jax.random.split(jax.random.PRNGKey(args.seed))
    state = b.create_iql_train_state(init_key, data.observations[0], data.actions[0], cfg)
    update = jax.jit(partial(b.IQL.update_n_times_all, config=cfg, max_cost=float(cap)))
    keys = jax.random.split(key, args.steps // chunk)
    start = time.monotonic()
    writer = None
    with (args.output / "metrics.csv").open("x", newline="") as stream:
        for k, subkey in enumerate(keys, 1):
            state, metrics = update(train_state=state, dataset=data, rng=subkey)
            step = k * chunk
            if k == 1 or step % args.log_every == 0 or step in checkpoints:
                row = dict(step=step, **{name: float(val) for name, val in metrics.items()})
                row["seconds"] = round(time.monotonic() - start, 2)
                print(json.dumps(row, allow_nan=False), flush=True)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
            if step in checkpoints:
                export(b, cfg, state, mean, std, dict(meta, step=step), raw,
                       args.output / f"bcrl-{step}.npz")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", type=Path, default=Path("output/upstream-bcrl"))
    p.add_argument("--data", type=Path, default=Path("dataset") / VERSION)
    p.add_argument("--output", type=Path, required=True, help="New directory")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--checkpoint-at", type=int, nargs="+", default=[])
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--normalize", action="store_true", help="Upstream normalize_cost_and_reward")
    p.add_argument("--max-cost-to-learn", type=float, help="Upstream budget ceiling in raw units")
    p.add_argument("--cost-limit", type=float, default=.05, help="Default raw budget for deployment only")
    train(p.parse_args())


if __name__ == "__main__":
    main()
