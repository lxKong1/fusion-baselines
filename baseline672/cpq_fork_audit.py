"""Read-only check: from the same MetaDrive prefix, execute one changed action.

Continue with the same deployed policy on BOTH branches. The measured return is
not the stochastic CPQ Bellman target and these rollouts never enter training.
"""
import argparse
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

from .cpq_core import EnsembleQCritic
from .cpq_policy import load_policy
from .cpq_support import transform_states
from .data import sha256
from .drive import build_environment_config, drive_episode
from .matched_env import RebuildOnReset
from fusion.costs import COLLISION_KEYS, collision_from_record, safety_cost_from_record


def branches(action):
    for axis, delta in enumerate((.08, .15)):
        out = []
        for sign in (-1, 1):
            a = action.copy()
            a[axis] = np.clip(a[axis] + sign * delta, -1., 1.)
            out.append(a)
        yield axis, out


def values(payload):
    cfg = payload["config"]
    result = []
    for key, n in (("reward", cfg["num_q"]), ("cost", cfg["num_qc"])):
        q = EnsembleQCritic(35, 2, cfg["c_hidden_sizes"], nn.ReLU, n).eval()
        q.load_state_dict(payload["value_audit"][key], strict=True)
        result.append(q)
    return result


def reset(env, policy, seed):
    random.seed(seed)
    np.random.seed(seed)
    obs = env.reset(force_seed=seed)
    policy.reset()
    return obs


def advance(env, policy, obs, action):
    obs, reward, done, info = env.step(action)
    if not np.allclose(action, info["raw_action"], atol=1e-6, rtol=0):
        raise RuntimeError("fork action differs from executed control")
    if not any(k in info for k in COLLISION_KEYS + ("out_of_road",)):
        raise ValueError("missing simulator event flags")
    if getattr(getattr(env, "vehicle", None), "expert_takeover", False):
        raise RuntimeError("unexpected expert takeover in fork")
    cost = safety_cost_from_record(info)
    policy.observe(action, reward, cost)
    status = ("collision" if collision_from_record(info) else "off_road" if info.get("out_of_road")
              else "success" if info.get("arrive_dest") else "timeout" if info.get("max_step")
              else "other_terminal" if done else None)
    return obs, float(reward), cost, status


@torch.no_grad()
def probe(env, policy, critics, payload, seed, at, horizon):
    # First collect a physical prefix, never reuse a hypothetical next state.
    obs = reset(env, policy, seed)
    prefix = []
    for _ in range(at):
        a = policy.act(obs)
        obs, r, c, end = advance(env, policy, obs, a)
        if end:
            return {"skip": "ended_before_split", "prefix_outcome": end}
        prefix.append((a, r))
    anchor = np.asarray(obs["state"]).copy()
    lidar = np.asarray(obs["lidar"]).copy()
    action = policy.act(obs)
    x = anchor if policy.norm is None else transform_states(anchor, *policy.norm)
    x = torch.as_tensor(x)[None]
    pairs = []
    for axis, controls in branches(action):
        pair = []
        for a in controls:
            obs = reset(env, policy, seed)
            for prev, old_r in prefix:
                obs, r, _, end = advance(env, policy, obs, prev)
                if end or not np.isclose(r, old_r, atol=1e-6, rtol=0):
                    raise RuntimeError("prefix reward/termination not reproducible")
            if not (np.allclose(obs["state"], anchor, atol=1e-6, rtol=0) and
                    np.allclose(obs["lidar"], lidar, atol=1e-6, rtol=0)):
                raise RuntimeError("prefix state/lidar not reproducible at %s:%s: %g/%g" % (
                    seed, at, np.max(np.abs(obs["state"] - anchor)), np.max(np.abs(obs["lidar"] - lidar))))
            qa = [q.predict(x, torch.as_tensor(a)[None])[0].item() for q in critics]
            total, first25, terminal, num = 0., 0., None, 0
            for i in range(horizon - at):
                applied = a if i == 0 else policy.act(obs)
                obs, r, _, terminal = advance(env, policy, obs, applied)
                total += payload["config"]["gamma"] ** i * r
                if i < 25:
                    first25 = total
                num = i + 1
                if terminal:
                    break
            pair.append(dict(a=a.tolist(), qr=qa[0], qc=qa[1],
                             passes=qa[1] <= payload["config"]["q_threshold"],
                             discounted_return=total, first25=first25, steps=num,
                             outcome=terminal or "timeout"))
        pairs.append({"axis": axis, "minus": pair[0], "plus": pair[1]})
    return {"base_action": action.tolist(), "pairs": pairs}


def summarize(paths):
    rows = [json.loads(line) for path in paths for line in path.read_text().splitlines()]
    keys = {(r["checkpoint_sha256"], r["scene"], r["traffic_density"], r["seed"], r["at"]) for r in rows}
    if not rows or len(keys) != len(rows):
        raise ValueError("empty or duplicate fork evaluation")
    out = {"roots": len(rows), "unreached": sum("skip" in r for r in rows)}
    for axis, name in enumerate(("steer", "long")):
        pairs = [p for r in rows for p in r.get("pairs", []) if p["axis"] == axis]
        valid = [(p["minus"], p["plus"]) for p in pairs if p["minus"]["passes"] and p["plus"]["passes"]]
        diffs = [(b["qr"]-a["qr"], b["discounted_return"]-a["discounted_return"]) for a, b in valid]
        # Count material empirical preferences only, not microscopic physics jitter.
        comparable = [(q, ret) for q, ret in diffs if abs(ret) > 1 and abs(q) > 1e-6]
        out[name] = dict(pairs=len(pairs), both_pass=len(valid), comparable=len(comparable),
                         q_favors_plus=sum(q > 1e-6 for q, _ in diffs),
                         real_favors_plus=sum(ret > 0 for _, ret in comparable),
                         agree=sum(q*ret > 0 for q, ret in comparable))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--results", type=Path)
    p.add_argument("--summarize", type=Path, nargs="+", help="read previously collected fork rows only")
    p.add_argument("--matched-drive", action="store_true",
                   help="full episodes, fresh engine per seed; log initial state/lidar digest")
    p.add_argument("--scene", choices=list("SORTX"), default="O")
    p.add_argument("--traffic-density", type=float, default=.2)
    p.add_argument("--seed", type=int, default=948000)
    p.add_argument("--episodes", type=int, default=4)
    p.add_argument("--at", type=int, nargs="+", default=[45, 95])
    args = p.parse_args()
    if args.summarize:
        print(json.dumps(summarize(args.summarize), indent=2))
        return
    if args.checkpoint is None or args.results is None:
        p.error("evaluation requires --checkpoint and --results")
    args.horizon, args.render, args.algo = 1000, False, "cpq"
    if min(args.at) < 0 or max(args.at) >= args.horizon or args.episodes < 1:
        p.error("invalid prefix or episode count")
    payload = torch.load(str(args.checkpoint), map_location="cpu")
    if not args.matched_drive and "value_audit" not in payload:
        p.error("train with --save-value-audit")
    if args.results.exists():
        p.error("choose a new results file")
    torch.set_num_threads(1)
    policy = load_policy(args.checkpoint)
    critics = None if args.matched_drive else values(payload)
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    from panda3d.core import loadPrcFileData
    loadPrcFileData("", "load-display p3tinydisplay\nnotify-level-display fatal\n"
                        "notify-level-tinydisplay fatal\nmodel-cache-dir\naudio-library-name null")
    from fusion.envs.envs import State_TopDownMetaDriveEnv
    env = RebuildOnReset(State_TopDownMetaDriveEnv, build_environment_config(args))
    digest = sha256(args.checkpoint)
    try:
        with args.results.open("x", encoding="utf8") as f:
            for seed in range(args.seed, args.seed + args.episodes):
                if args.matched_drive:
                    row = drive_episode(env, policy, seed, args.horizon, action_stats=True)
                    row.update(scene=args.scene, traffic_density=args.traffic_density, algo="cpq",
                               checkpoint_sha256=digest, initial_obs_sha256=env.initial_obs_sha256)
                    print(json.dumps(row, allow_nan=False), file=f, flush=True)
                    continue
                for at in args.at:
                    row = probe(env, policy, critics, payload, seed, at, args.horizon)
                    row.update(seed=seed, at=at, scene=args.scene, traffic_density=args.traffic_density,
                               checkpoint_sha256=digest)
                    print(json.dumps(row, allow_nan=False), file=f, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
