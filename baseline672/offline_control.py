"""Shared transition, network and run plumbing for offline control baselines."""
import argparse
import csv
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from torch import nn

from .cpq_policy import Replay
from .data import MANIFEST_SHA256, VERSION, load_episodes


FORMAT = "offline672-control-v1"


def parser(name, width):
    p = argparse.ArgumentParser(description="Train " + name + " offline on offline672-v1.")
    p.add_argument("--data", type=Path, default=Path("dataset") / VERSION)
    p.add_argument("--output", type=Path, required=True, help="new deployment checkpoint (.pt)")
    p.add_argument("--steps", type=int, required=True, help="number of minibatch updates")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--hidden-dim", type=int, default=width)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--checkpoint-at", type=int, nargs="+", default=[], metavar="STEP",
                   help="also save deployable policies at these intermediate updates")
    return p


def mlp(dims, norm=False, orthogonal=False):
    layers = []
    for i, (d_in, d_out) in enumerate(zip(dims, dims[1:])):
        layer = nn.Linear(d_in, d_out)
        if orthogonal:
            nn.init.orthogonal_(layer.weight, gain=math.sqrt(2))
            nn.init.zeros_(layer.bias)
        layers.append(layer)
        if i < len(dims) - 2:
            if norm:
                layers.append(nn.LayerNorm(d_out, eps=1e-6))
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class TwinQ(nn.Module):
    """Two independent estimates; always returns [2,B], including when B=1."""
    def __init__(self, width, norm=False, orthogonal=False):
        super().__init__()
        self.towers = nn.ModuleList(mlp([37, width, width, 1], norm, orthogonal) for _ in range(2))

    def forward(self, s, a):
        x = torch.cat((s, a), dim=-1)
        return torch.stack([tower(x).squeeze(-1) for tower in self.towers])


def target(net):
    return deepcopy(net).requires_grad_(False)


@torch.no_grad()
def polyak(online, frozen, rate=0.005):
    for p, q in zip(online.parameters(), frozen.parameters()):
        q.lerp_(p, rate)


def expectile(error, level):
    return (torch.where(error >= 0, level, 1.0 - level) * error.square()).mean()


def advantage_weight(adv, temperature):
    return (temperature * adv.detach()).clamp(max=math.log(100.)).exp()


def optimize(optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


def online_state(obs, device):
    s = np.asarray(obs["state"], dtype=np.float32)
    if s.shape != (35,) or not np.isfinite(s).all():
        raise ValueError("expected finite current state35 from obs['state']")
    return torch.as_tensor(s, device=device).unsqueeze(0)


def read_checkpoint(path, name, device):
    # Torch 1.10: only load a checkpoint from a trusted source.
    obj = torch.load(str(path), map_location=device)
    if obj.get("format") != FORMAT or obj.get("algorithm") != name:
        raise ValueError("not an offline672 " + name + " deployment checkpoint")
    return obj


def fit(args, name, revision, factory):
    """factory receives the sealed data and returns model, update(batch), serializable config."""
    if min(args.steps, args.batch_size, args.threads, args.hidden_dim, args.log_every) < 1:
        raise ValueError("steps, batch size, width, threads and log interval must be positive")
    if not 0 < args.gamma < 1 or args.seed < 0:
        raise ValueError("require 0 < gamma < 1 and a nonnegative seed")
    outfile = args.output
    logfile = outfile.with_suffix(".metrics.csv")
    steps = getattr(args, "checkpoint_at", [])
    if len(set(steps)) != len(steps) or any(n < 1 or n >= args.steps for n in steps):
        raise ValueError("intermediate steps must be distinct and strictly inside the training run")
    extra = {n: outfile.with_name(outfile.stem + "-step%d" % n + outfile.suffix) for n in steps}
    if outfile == logfile or any(path.exists() for path in [outfile, logfile, *extra.values()]):
        raise FileExistsError("choose a fresh checkpoint and metrics filename")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    episodes = load_episodes(args.data, safe_only=False)
    replay = Replay(episodes)  # Uniform real transitions, within-episode s', timeout != terminal.
    _, _, _, _, c, terminated = replay.arrays
    summary = dict(episodes=len(episodes), transitions=len(c), positive_cost=int(c.sum()),
                   terminated=int(terminated.sum()), truncated=replay.truncations,
                   dataset=VERSION, manifest_sha256=MANIFEST_SHA256)
    if (len(episodes), len(c), int(c.sum()), int(terminated.sum()), replay.truncations) != (672, 141345, 115, 671, 1):
        raise ValueError("unexpected offline672 coverage: " + str(summary))
    model, update, cfg = factory(args, replay, episodes)
    print(json.dumps({"algorithm": name, "data": summary, "config": cfg}), flush=True)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    positive_seen = torch.zeros((), device=args.device)
    def save(path, step):
        # A concurrent evaluator must see a complete archive or no archive.
        # A hard link within the same directory also guarantees never replacing an existing run.
        with tempfile.NamedTemporaryFile(dir=path.parent) as ckpt:
            torch.save(dict(format=FORMAT, algorithm=name, upstream_revision=revision, config=cfg,
                            data=summary, steps=step, batch_size=args.batch_size, seed=args.seed,
                            weights={k: v.detach().cpu() for k, v in model.state_dict().items()}), ckpt)
            ckpt.flush()
            os.link(ckpt.name, path)
    with logfile.open("x", newline="", encoding="utf8") as f:
        writer = None
        for step in range(1, args.steps + 1):
            batch = replay.sample(rng, args.batch_size, args.device)
            positive_seen += batch[4].sum()
            metrics = update(batch)
            if step == 1 or step == args.steps or step % args.log_every == 0:
                row = dict(step=step, positive_draws=int(positive_seen.item()),
                           **{k: float(v) for k, v in metrics.items()})
                if not all(math.isfinite(v) for v in row.values()):
                    raise FloatingPointError("nonfinite training metric at step " + str(step))
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(json.dumps(row), flush=True)
            if step in extra:
                save(extra[step], step)
    save(outfile, args.steps)
    print("saved " + name + ": " + str(outfile), flush=True)
