"""Load one trusted policy checkpoint and actually drive in MetaDrive (no REF)."""
import argparse
from contextlib import nullcontext
import hashlib
import importlib
import json
import os
from pathlib import Path
import random

import numpy as np
from fusion.costs import COLLISION_KEYS, collision_from_record, safety_cost_from_record


MODULES = {"fusion": "fusion_policy", "safe-bc": "safe_bc", "cpq": "cpq_policy",
           "caps-iql": "caps_iql", "gdcbf": "gdcbf", "lspc": "lspc", "bcrl": "bcrl"}


def build_environment_config(args):
    from metadrive.manager.traffic_manager import TrafficMode

    return {
        "use_render": args.render,
        "offscreen_render": True,
        "window_size": (1100, 760),
        # MetaDrive's map manager allocates valid seeds from start_seed through
        # start_seed + environment_num - 1. Each rollout episode deliberately
        # uses the next seed, so reserve the whole requested range up front.
        "environment_num": args.episodes,
        "start_seed": args.seed,
        "frame_stack": 3,
        "safe_rl_env": False,
        "random_traffic": False,
        "accident_prob": 0,
        "distance": 20,
        "vehicle_config": {
            "lidar": {"num_lasers": 240, "distance": 50, "num_others": 4}
        },
        "map_config": {"type": "block_sequence", "config": args.scene},
        "traffic_density": args.traffic_density,
        "traffic_mode": TrafficMode.Trigger,
        "horizon": args.horizon - 1,
        "fusion_bev_observation": args.algo == "fusion",
    }


def drive_episode(env, policy, seed, horizon, render=False, action_stats=False):
    obs = env.reset(force_seed=seed)
    policy.reset()
    if hasattr(policy, "seed_episode"):
        policy.seed_episode(seed)
    total_r, total_c, env_cost = 0., 0., 0.
    controls = [] if action_stats else None
    for step in range(1, horizon + 1):
        a = np.asarray(policy.act(obs), dtype=np.float32)
        if a.shape != (2,) or not np.isfinite(a).all() or np.max(np.abs(a)) > 1.00001:
            raise ValueError(f"invalid steering/throttle action at {step}: {a}")
        a = np.clip(a, -1., 1.)
        obs, reward, done, info = env.step(a)
        actual = np.asarray(info["raw_action"], dtype=np.float32)
        if actual.shape != (2,) or not np.allclose(actual, a, atol=1e-6, rtol=0):
            raise RuntimeError("simulator did not execute the loaded policy's action")
        if controls is not None:
            controls.append(actual.copy())
        if getattr(getattr(env, "vehicle", None), "expert_takeover", False):
            raise RuntimeError("unexpected expert takeover in baseline rollout")
        # Pass raw first-event cost to the policy. A dense environmental cost,
        # e.g. for proximity, is not an incident and must not spend CAPS's budget.
        if not any(k in info for k in COLLISION_KEYS + ("out_of_road",)):
            raise ValueError("cannot distinguish accident cost: missing simulator event flags")
        cost = safety_cost_from_record(info)
        env_cost += float(info["cost"])
        policy.observe(actual, float(reward), cost)
        total_r += float(reward)
        total_c += cost
        if render:
            env.render(mode="human")
        if done or cost > 0 or step == horizon:
            crash = collision_from_record(info)
            outcome = ("collision" if crash else "off_road" if info.get("out_of_road") else
                       "success" if info.get("arrive_dest") else
                       "timeout" if info.get("max_step") or step == horizon else "other_terminal")
            row = dict(seed=seed, steps=step, outcome=outcome, reward=total_r, cost=total_c,
                       env_cost=env_cost)
            if controls is not None:
                applied = np.asarray(controls)
                row["applied_controls"] = dict(mean_steer=float(applied[:, 0].mean()),
                                               mean_long=float(applied[:, 1].mean()),
                                               min_long=float(applied[:, 1].min()),
                                               max_long=float(applied[:, 1].max()),
                                               fraction_brake=float((applied[:, 1] < 0.).mean()))
            if hasattr(policy, "episode_metrics"):
                row["policy_metrics"] = policy.episode_metrics()
            return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--algo", choices=MODULES, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--scene", choices=list("SORTX"), default="O")
    p.add_argument("--seed", type=int, default=940000)
    p.add_argument("--horizon", type=int, default=1000)
    p.add_argument("--traffic-density", type=float, default=.2)
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--fresh-env", action="store_true",
                   help="rebuild the engine per seed and log initial state/lidar hash for paired tests")
    p.add_argument("--gdcbf-candidates", type=int, help="GDCBF only: override proposal count for barrier selection")
    p.add_argument("--gdcbf-repeat-final", type=int, help="GDCBF only: override final DDPM repeats")
    p.add_argument("--cost-limit", type=float, default=None,
                   help="CAPS-IQL/BCRL: override the checkpoint's raw episode budget [0,1]")
    p.add_argument("--render", action="store_true", help="Open the native MetaDrive window")
    p.add_argument("--action-stats", action="store_true", help="record actual steering/braking summary per episode")
    p.add_argument("--results", type=Path, help="also stream per-episode JSON to a new JSONL file")
    args = p.parse_args()
    if not (2 <= args.horizon <= 1000 and args.episodes > 0 and 0 <= args.traffic_density <= 1):
        p.error("expected horizon in [2,1000], positive episodes and density in [0,1]")
    if not args.checkpoint.is_file():
        p.error("checkpoint not found")
    if args.gdcbf_candidates is not None and (args.algo != "gdcbf" or args.gdcbf_candidates < 1):
        p.error("--gdcbf-candidates requires GDCBF and a positive integer")
    if args.gdcbf_repeat_final is not None and (args.algo != "gdcbf" or args.gdcbf_repeat_final < 0):
        p.error("--gdcbf-repeat-final requires GDCBF and a nonnegative integer")
    if args.cost_limit is not None and (args.algo not in ("caps-iql", "bcrl") or not 0 <= args.cost_limit <= 1):
        p.error("--cost-limit is a CAPS-IQL/BCRL raw budget in [0,1]")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    from panda3d.core import loadPrcFileData
    # TinyDisplay's 84x84 texture warnings concern the unused Panda display;
    # policy BEV is generated by the independent SDL semantic renderer.
    headless = "" if args.render else ("load-display p3tinydisplay\n"
                                       "notify-level-display fatal\nnotify-level-tinydisplay fatal\n")
    loadPrcFileData("", headless + "model-cache-dir\naudio-library-name null")
    import torch
    from fusion.envs.envs import State_TopDownMetaDriveEnv
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    module = importlib.import_module("baseline672." + MODULES[args.algo])
    policy = module.load_policy(args.checkpoint, args.device)
    if args.gdcbf_candidates is not None:
        policy.n = args.gdcbf_candidates
    if args.gdcbf_repeat_final is not None:
        policy.repeat_final = args.gdcbf_repeat_final
    if args.algo in ("caps-iql", "bcrl"):
        policy.configure(args.horizon, args.cost_limit)
    config = build_environment_config(args)
    digest = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if args.results and args.results.exists():
        p.error("--results already exists; choose a fresh file")
    from .matched_env import RebuildOnReset
    env = (RebuildOnReset(State_TopDownMetaDriveEnv, config) if args.fresh_env
           else State_TopDownMetaDriveEnv(config))
    try:
        with (args.results.open("x", encoding="utf8") if args.results else nullcontext()) as log:
            for i in range(args.episodes):
                result = drive_episode(env, policy, args.seed + i, args.horizon, args.render, args.action_stats)
                result.update(algo=args.algo, checkpoint_sha256=digest, scene=args.scene,
                              traffic_density=args.traffic_density)
                if args.fresh_env:
                    result["initial_obs_sha256"] = env.initial_obs_sha256
                line = json.dumps(result, allow_nan=False)
                print(line, flush=True)
                if log is not None:
                    print(line, file=log, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
