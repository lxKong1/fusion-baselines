"""Train the offline672 adaptation of the repository CPQ; no sensor or env at train time."""
import argparse
from copy import deepcopy
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from baseline672.data import VERSION, load_episodes, sha256
from .cpq_core import CPQ, CPQMetaDriveConfig, SquashedGaussianMLPActor, logged_action_nll
from .cpq_support import (action_space_init_loss, fit_support, latent_kl, read_terminal_probe,
                          standardize_replay, terminal_probe, transform_states)
from .cpq_actor_mc import update_mc
from .cpq_local_actor import LocalActor, physical_action


SCHEMA = "offline672-cpq-policy-v1"
LOCAL_SCHEMA = "offline672-cpq-local-policy-v2"


class Replay:
    """Uniform transitions, not uniform episodes. Never join s' across a reset."""
    def __init__(self, episodes):
        pieces = [[] for _ in range(6)]
        self.truncations = 0
        for ep in episodes:
            s, a = ep["states"], ep["actions"]
            n = len(a)
            r, c, term, trunc = [np.asarray(ep[k]) for k in
                                 ("rewards", "costs", "terminated", "truncated")]
            if (n < 1 or s.shape != (n+1, 35) or a.shape != (n, 2)
                    or any(v.shape != (n,) for v in (r, c, term, trunc))
                    or np.any(np.abs(a) > 1.000001)
                    or not all(np.isfinite(v).all() for v in (s, a, r, c))
                    or not np.isin(c, [0, 1]).all()
                    or not np.isin(term, [0, 1]).all() or not np.isin(trunc, [0, 1]).all()
                    or np.any(term[:-1]) or np.any(trunc[:-1])
                    or int(term[-1]) + int(trunc[-1]) != 1):
                raise ValueError("invalid CPQ episode/transition alignment")
            self.truncations += int(trunc[-1])
            # A timeout has a real final observation for bootstrapping, not a
            # crash / successful terminal / reset observation.
            for parts, v in zip(pieces, (s[:-1], s[1:], a, r, c, term)):
                parts.append(v)
        self.arrays = tuple(np.concatenate(parts).astype(np.float32, copy=False) for parts in pieces)

    def sample(self, rng, size, device):
        ix = rng.integers(len(self.arrays[0]), size=size)
        return tuple(torch.from_numpy(v[ix]).to(device) for v in self.arrays)


def cost_target(cost, terminated, next_q, gamma, *, bounded=False):
    if cost.ndim != 1 or terminated.shape != cost.shape or next_q.shape != cost.shape:
        raise ValueError("scalar targets must be [B], not [B,1] broadcasting to [B,B]")
    if bounded:
        # At most one first incident in this dataset. Do NOT clip the online Qc
        # score used by the Actor or the separate OOD loss.
        next_q = next_q.clamp(0., 1.)
    return cost + gamma * (1 - terminated) * next_q


class Offline672CPQ(CPQ):
    """Repository CPQ by default; experimental first-event and OOD alternatives are opt-in."""
    def __init__(self, *args, ood_objective="legacy", cost_backup="legacy", **kwargs):
        super().__init__(*args, **kwargs)
        if ood_objective not in ("legacy", "margin", "conditional"):
            raise ValueError("unknown CPQ OOD objective")
        self.ood_objective = ood_objective
        if cost_backup not in ("legacy", "bounded"):
            raise ValueError("unknown CPQ cost backup")
        self.cost_backup = cost_backup
        self.support_threshold = None

    @torch.no_grad()
    def candidate_set(self, obs):
        # The distribution exposed by SquashedGaussianMLPActor is PRE tanh.
        _, _, dist = self.actor(obs, False, False, True)
        actions = self.max_action * physical_action(self.actor, obs, dist.sample((self.sample_action_num,)))
        actions = actions.reshape(-1, self.action_dim)
        states = obs.repeat(self.sample_action_num, 1)
        if self.support_threshold is not None:
            kl = latent_kl(self.vae, states, actions)
            return states, actions, kl > self.support_threshold
        _, mean, std = self.vae(states, actions)
        kl = -0.5 * (1 + 2 * std.log() - mean.square() - std.square()).mean(-1)
        selected = kl >= torch.quantile(kl, 0.75)
        return states, actions, selected

    def ood_terms(self, states, actions, mask):
        # Preserve repository reduction (including unselected mass), using online Qc.
        candidate_q, _ = self.cost_critic.predict(states, actions)
        raw = (mask.to(candidate_q.dtype) * candidate_q).mean()
        if self.ood_objective == "conditional":
            # E[Qc | action selected by nu], not P(selected) * E[Qc | selected].
            # If nu is empty this batch gives no evidence for a dual update.
            raw = (mask.to(candidate_q.dtype) * candidate_q).sum() / mask.sum().clamp_min(1)
            regularizer = -self.log_alpha.exp() * (raw - self.qc_thres * mask.any())
        elif self.ood_objective == "legacy":
            regularizer = -self.log_alpha.exp() * (raw - self.qc_thres)
        else:
            # A high enough OOD score earns no further increase. Unit strength
            # equals legacy's initial alpha; the adaptive dual is not used in this arm.
            regularizer = ood_margin_loss(candidate_q, mask, self.qc_thres)
        return raw, regularizer

    def ood_cost(self, states, actions, mask):
        return self.ood_terms(states, actions, mask)[0]

    def cost_critic_loss(self, observations, next_observations, actions, costs, done):
        with torch.no_grad():
            next_action, _ = self._actor_forward(next_observations, False, False)
            next_q, _ = self.cost_critic_old.predict(next_observations, next_action)
            target = cost_target(costs, done, next_q, self.gamma,
                                 bounded=self.cost_backup == "bounded")
        _, qs = self.cost_critic.predict(observations, actions)
        states, cand, mask = self.candidate_set(observations)
        qc_ood, regularizer = self.ood_terms(states, cand, mask)
        mse = self.cost_critic.loss(target, qs)
        loss = mse + regularizer
        self.cost_critic_optim.zero_grad()
        loss.backward()
        self.cost_critic_optim.step()
        if self.ood_objective == "legacy" or (self.ood_objective == "conditional" and mask.any().item()):
            with torch.no_grad():
                self.log_alpha.add_(self.alpha_lr * self.log_alpha.exp() *
                                    (self.qc_thres - qc_ood.detach())).clamp_(-5., 5.)
        return loss, {"loss/cost_critic_loss": loss.item(), "loss/cost_td": mse.item(),
                      "ood_qc": qc_ood.item(), "alpha": self.log_alpha.exp().item(),
                      "candidate_ood_fraction": mask.float().mean().item()}


def ood_margin_loss(scores, selected, margin):
    if scores.ndim != 1 or selected.shape != scores.shape or selected.dtype != torch.bool:
        raise ValueError("expected flat candidate scores and matching boolean OOD mask")
    return (selected * torch.relu(margin - scores)).mean()


def warm_start_behavior(model, replay, args):
    # Dedicated RNG and optimizer: the policy-learning batches, critic initialization
    # and Adam moments of the comparison arm are not changed by the warmup.
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, 3701]))
    opt = torch.optim.Adam(model.actor.parameters(), lr=3e-4)
    x, _, actions, _, _, _ = replay.arrays
    avg = None
    count = 0
    tail = getattr(args, "init_average", 0)
    for i in range(1, args.behavior_warmup + 1):
        idx = rng.integers(len(x), size=args.batch_size)
        s = torch.as_tensor(x[idx], device=args.device)
        a = torch.as_tensor(actions[idx], device=args.device)
        loss = (action_space_init_loss(model.actor, s, a) if getattr(args, "init_method", "nll") == "action-mse"
                else logged_action_nll(model.actor, s, a).mean())
        if not torch.isfinite(loss).item():
            raise FloatingPointError("nonfinite CPQ behavior warmup loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        # Optional SWA of this same run's last behavior weights. Never average
        # CPQ policies or distinct training seeds; no validation rollouts here.
        if tail and i > args.behavior_warmup - tail and (args.behavior_warmup - i) % 50 == 0:
            count += 1
            with torch.no_grad():
                if avg is None:
                    avg = [p.detach().clone() for p in model.actor.parameters()]
                else:
                    for v, p in zip(avg, model.actor.parameters()):
                        v.lerp_(p, 1. / count)
        if i == args.behavior_warmup:
            print("behavior_warmup=%d init_loss=%.6g" % (i, loss.item()), flush=True)
    if avg is not None:
        with torch.no_grad():
            for p, v in zip(model.actor.parameters(), avg):
                p.copy_(v)
    model.actor.zero_grad(set_to_none=True)
    model.actor_old.load_state_dict(model.actor.state_dict())


def prefit_critics(model, replay, args):
    """Give both CPQ Bellman operators a stationary initial policy before allowing improvement."""
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, 7451]))
    dev = torch.device(args.device)
    with torch.random.fork_rng(devices=[dev] if dev.type == "cuda" else []):
        torch.random.default_generator.manual_seed(args.seed + 7451)
        if dev.type == "cuda":
            with torch.cuda.device(dev):
                torch.cuda.manual_seed(args.seed + 7451)
        for _ in range(args.critic_warmup):
            s, t, a, r, c, term = replay.sample(rng, args.batch_size, dev)
            if model.support_threshold is None:
                # Same online detector training as in a normal CPQ update.
                # Only the Actor update is postponed, not the VAE update.
                model.vae_loss(s, a)
            qr, _ = model.critic_loss(s, t, a, r, term)
            qc, _ = model.cost_critic_loss(s, t, a, c, term)
            model.sync_weight()
        if not (torch.isfinite(qr) and torch.isfinite(qc)):
            raise FloatingPointError("nonfinite warmup critic loss")


class DeploymentPolicy:
    def __init__(self, actor, device, normalizer=None):
        self.actor, self.device = actor.eval(), device
        self.norm = None
        if normalizer is not None:
            mean, scale = (np.asarray(normalizer[k], dtype=np.float32) for k in ("mean", "scale"))
            if mean.shape != (35,) or scale.shape != (35,) or not np.isfinite(mean).all() or not (
                    np.isfinite(scale) & (scale > 0)).all():
                raise ValueError("invalid CPQ state normalization")
            mask = normalizer.get("zero_after_norm", [])
            if mask not in ([], [4, 5, 6]):
                raise ValueError("unexpected CPQ state feature mask")
            self.norm = (mean, scale, mask)

    def reset(self):
        pass

    def observe(self, action, reward, cost):
        pass

    @torch.no_grad()
    def act(self, obs):
        s = np.asarray(obs["state"], dtype=np.float32)
        if s.shape != (35,) or not np.isfinite(s).all():
            raise ValueError("CPQ requires a finite current state35")
        if self.norm is not None:
            s = transform_states(s, *self.norm)
        a, _ = self.actor(torch.tensor(s, device=self.device)[None, :],
                          deterministic=True, with_logprob=False)
        return a[0].cpu().numpy()


def load_policy(checkpoint, device="cpu"):
    # PyTorch 1.10 checkpoints: only load your own or otherwise trusted files.
    payload = torch.load(str(checkpoint), map_location=device)
    if payload.get("schema") not in (SCHEMA, LOCAL_SCHEMA) or payload.get("algorithm") != "cpq":
        raise ValueError("not an offline672 CPQ policy checkpoint")
    hidden = payload["config"]["a_hidden_sizes"]
    actor = SquashedGaussianMLPActor(35, 2, hidden, nn.ReLU)
    if payload["schema"] == LOCAL_SCHEMA:
        actor = LocalActor(actor, hidden, payload["config"]["policy_radius"])
    actor = actor.to(device)
    actor.load_state_dict(payload["actor_state"], strict=True)
    return DeploymentPolicy(actor, device, payload["config"].get("state_normalizer"))


def save_policy(path, model, config, steps, summary):
    payload = dict(schema=LOCAL_SCHEMA if isinstance(model.actor, LocalActor) else SCHEMA,
                   algorithm="cpq", dataset=VERSION, config=config,
                   steps=steps, data_summary=summary,
                   actor_state={k: v.detach().cpu() for k, v in model.actor.state_dict().items()})
    if config.get("save_value_audit") and steps:
        # Inference-only audit of action rankings. Not used by the deployed driver
        # or by any optimizer. Save the online critics that the Actor actually saw.
        payload["value_audit"] = {k: {n: v.detach().cpu() for n, v in critic.state_dict().items()}
                                  for k, critic in (("reward", model.critic), ("cost", model.cost_critic))}
    with Path(path).open("xb") as f:  # inference checkpoint, never overwrite a previous run
        torch.save(payload, f)


def train(args):
    path = Path(args.output)
    metrics = path.with_suffix(".metrics.csv")
    if any(step <= 0 or step >= args.steps for step in args.checkpoint_at):
        raise ValueError("intermediate checkpoints must lie strictly inside the run")
    partial = {step: path.with_name(path.stem + "-step" + str(step) + path.suffix)
               for step in args.checkpoint_at}
    initial = path.with_name(path.stem + "-before-cpq" + path.suffix)
    if args.behavior_warmup < 0:
        raise ValueError("negative behavior warmup")
    if ((args.support_quantile is None) != (args.vae_pretrain == 0) or args.vae_pretrain < 0 or
            (args.support_quantile is not None and not 0 < args.support_quantile < 1)):
        raise ValueError("specify both --support-quantile (0,1) and positive --vae-pretrain, or neither")
    if not math.isfinite(args.initial_alpha) or args.initial_alpha <= 0 or not -5 <= math.log(args.initial_alpha) <= 5:
        raise ValueError("initial multiplier must be positive and within the dual bounds")
    if args.ood_objective == "margin" and args.initial_alpha != 1.:
        raise ValueError("the finite-margin ablation does not use a dual multiplier")
    if not math.isfinite(args.recovery_weight) or args.recovery_weight < 0:
        raise ValueError("recovery weight must be finite and nonnegative")
    if args.policy_samples < 1 or (args.actor_estimator == "score" and args.policy_samples < 2):
        raise ValueError("score estimation requires at least two independent draws per state")
    if args.recovery_weight and args.policy_samples != 1:
        raise ValueError("multi-draw experiment uses only the CPQ actor objective")
    if args.actor_lr is not None and not (math.isfinite(args.actor_lr) and args.actor_lr > 0):
        raise ValueError("invalid actor learning rate")
    if args.init_method != "nll" and not args.behavior_warmup:
        raise ValueError("--init-method action-mse requires --behavior-warmup")
    if args.init_average and (args.init_average < 100 or args.init_average > args.behavior_warmup):
        raise ValueError("behavior averaging tail must fit in warmup and cover at least two snapshots")
    if args.policy_radius and (not args.behavior_warmup or args.recovery_weight or
                               not all(math.isfinite(v) and 0 < v <= 2 for v in args.policy_radius)):
        raise ValueError("local policy needs behavior warmup, positive radii <=2 and no imitation during CPQ")
    if args.critic_warmup < 0:
        raise ValueError("critic prefit must be nonnegative")
    if (any(p.exists() for p in [path, metrics, *partial.values()]) or path == metrics
            or (args.behavior_warmup and initial.exists())):
        raise FileExistsError("choose a fresh checkpoint and metrics filename")
    if min(args.steps, args.batch_size, args.threads) < 1 or not math.isfinite(args.cost_limit) or args.cost_limit < 0:
        raise ValueError("invalid update budget, batch size, threads or cost limit")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    episodes = load_episodes(args.data)
    replay = Replay(episodes)
    if args.mask_control_history and not args.normalize_states:
        raise ValueError("control history ablation requires --normalize-states")
    normalizer = standardize_replay(replay, args.mask_control_history) if args.normalize_states else None
    probe = terminal_probe(replay, args.device) if args.terminal_audit else None
    summary = dict(episodes=len(episodes), transitions=len(replay.arrays[0]),
                   costs=int(replay.arrays[4].sum()), truncations=replay.truncations,
                   dataset_manifest_sha256=sha256(Path(args.data)/"manifest.json"))
    if tuple(summary[k] for k in ("episodes", "transitions", "costs", "truncations")) != (672, 141345, 115, 1):
        raise ValueError("unexpected offline672 CPQ training coverage")
    defaults = CPQMetaDriveConfig()
    arch = {k: getattr(defaults, k) for k in
            ("a_hidden_sizes", "c_hidden_sizes", "vae_hidden_sizes", "sample_action_num",
             "gamma", "tau", "beta", "num_q", "num_qc", "qc_scalar", "episode_len")}
    arch.update(state_dim=35, action_dim=2, max_action=1., cost_limit=args.cost_limit)
    if args.vae_kl_weight is not None:
        if not math.isfinite(args.vae_kl_weight) or args.vae_kl_weight <= 0:
            raise ValueError("VAE KL weight must be positive and finite")
        arch["beta"] = args.vae_kl_weight
    if args.cost_critics is not None:
        arch["num_qc"] = args.cost_critics
    model = Offline672CPQ(**arch, device=args.device, ood_objective=args.ood_objective,
                          cost_backup=args.cost_backup)
    lr = {k: getattr(defaults, k) for k in ("actor_lr", "critic_lr", "alpha_lr", "vae_lr")}
    if args.actor_lr is not None:
        lr["actor_lr"] = args.actor_lr
    model.setup_optimizers(**lr)
    model.log_alpha.fill_(math.log(args.initial_alpha))
    config = dict(arch, **lr, seed=args.seed, batch_size=args.batch_size, reward_scale=1., cost_scale=1.,
                  threads=args.threads, device=args.device, training_steps=args.steps)
    config.update(q_threshold=model.q_thres, ood_threshold=model.qc_thres,
                  ood_objective=args.ood_objective, cost_backup=args.cost_backup,
                  gate_audit=args.gate_audit, behavior_warmup=args.behavior_warmup,
                  recovery_weight=args.recovery_weight)
    if args.save_value_audit:
        config["save_value_audit"] = True
    config.update(state_normalizer=normalizer, initial_alpha=args.initial_alpha,
                  vae_pretrain=args.vae_pretrain, support_quantile=args.support_quantile,
                  actor_estimator=args.actor_estimator, policy_samples=args.policy_samples, init_method=args.init_method,
                  terminal_audit=args.terminal_audit, policy_radius=args.policy_radius,
                  critic_warmup=args.critic_warmup, init_average=args.init_average)
    if args.support_quantile is not None:
        model.support_threshold, config["support_fit"] = fit_support(
            model, replay, args.vae_pretrain, args.support_quantile, args.seed, args.batch_size)
    print(json.dumps({"data": summary, "config": config}, sort_keys=True), flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    if args.behavior_warmup:
        warm_start_behavior(model, replay, args)
        # Pure-imitation control for paired driving. No CPQ update yet.
        save_policy(initial, model, config, 0, summary)
        if args.policy_radius:
            # Do not perturb the later training RNG for the temporary layer constructors.
            with torch.random.fork_rng(devices=[]):
                model.actor = LocalActor(model.actor, model.a_hidden_sizes, args.policy_radius).to(args.device)
            model.actor_old = deepcopy(model.actor).eval()
            model.actor_optim = torch.optim.Adam((p for p in model.actor.parameters() if p.requires_grad),
                                                lr=lr["actor_lr"])
    if args.critic_warmup:
        prefit_critics(model, replay, args)
    with metrics.open("x", encoding="utf-8", newline="") as f:
        writer = None
        period_n = period_zero = period_pass = period_recover = period_draws = 0
        for step in range(1, args.steps+1):
            s, ns, a, r, c, terminal = replay.sample(rng, args.batch_size, args.device)
            write_row = step == 1 or step % 100 == 0 or step == args.steps
            stats = {}
            vae_result = model.vae_loss(s, a) if model.support_threshold is None else (
                None, {"loss/loss_vae": config["support_fit"]["vae_last_loss"]})
            audit = a if args.gate_audit and write_row else None
            for _, vals in (vae_result, model.critic_loss(s, ns, a, r, terminal),
                            model.cost_critic_loss(s, ns, a, c, terminal)):
                stats.update(vals)
            if args.policy_samples == 1:
                _, actor_stats = model.actor_loss(s, track_gate=args.gate_audit, audit_actions=audit,
                                                  recovery=(a, c, args.recovery_weight) if args.recovery_weight else None)
            else:
                _, actor_stats = update_mc(model, s, args.policy_samples, args.actor_estimator, args.gate_audit, audit)
            stats.update(actor_stats)
            model.sync_weight()
            if probe is not None and write_row:
                stats.update(read_terminal_probe(model, probe))
            if args.gate_audit:
                n = stats["actor_pass_n"]
                period_n += 1
                period_zero += int(n == 0)
                period_pass += n
                period_draws += stats.get("actor_draw_n", args.batch_size)
                period_recover += stats.get("recovery_n", 0)
            if not all(math.isfinite(v) for v in stats.values()):
                raise FloatingPointError("nonfinite CPQ training stats at step %d" % step)
            if write_row:
                if args.gate_audit:
                    stats.update(window_updates=period_n, window_zero_batches=period_zero,
                                 window_draws=period_draws, window_pass_rate=period_pass / period_draws,
                                 window_recovery_rate=period_recover / (period_n * args.batch_size))
                    period_n = period_zero = period_pass = period_recover = period_draws = 0
                row = dict(step=step, **stats)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
            if step == 1 or step % 1000 == 0 or step == args.steps:
                print("step=%d cost_td=%.6g actor_loss=%.6g" %
                      (step, stats["loss/cost_td"], stats["loss/actor_loss"]), flush=True)
            if step in partial:
                save_policy(partial[step], model, config, step, summary)
    save_policy(path, model, config, args.steps, summary)
    print("saved CPQ deployment checkpoint: %s" % path, flush=True)


def main():
    defaults = CPQMetaDriveConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=defaults.update_steps)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cost-limit", type=float, default=float(defaults.cost_limit))
    parser.add_argument("--gate-audit", action="store_true",
                        help="log true Actor pass counts without resampling or changing training")
    parser.add_argument("--terminal-audit", action="store_true", help="log train-domain Qc on logged failure vs success endpoints")
    parser.add_argument("--support-quantile", type=float, help="fixed latent KL quantile of all logged actions")
    parser.add_argument("--vae-pretrain", type=int, default=0, help="updates for the optional frozen support detector")
    parser.add_argument("--initial-alpha", type=float, default=1., help="initial CPQ OOD dual multiplier")
    parser.add_argument("--vae-kl-weight", type=float, help="tune existing KL weight; omit for original config")
    parser.add_argument("--save-value-audit", action="store_true",
                        help="include online reward/cost critics for offline diagnostics, not deployment")
    parser.add_argument("--normalize-states", action="store_true", help="fit and save train-only state standardization")
    parser.add_argument("--mask-control-history", action="store_true",
                        help="ablation: zero state35 current steering and previous controls (4:7) after normalization")
    parser.add_argument("--actor-estimator", choices=("pathwise", "score"), default="pathwise")
    parser.add_argument("--policy-samples", type=int, default=1, help="independent Actor draws per state (score requires >=2)")
    parser.add_argument("--actor-lr", type=float, help="override the CPQ actor learning rate")
    parser.add_argument("--policy-radius", type=float, nargs=2, metavar=("STEER", "LONG"),
                        help="opt-in local CPQ policy: maximum correction to a frozen behavior action")
    parser.add_argument("--critic-warmup", type=int, default=0, help="extra critic-only CPQ updates before joint training")
    parser.add_argument("--cost-critics", type=int, choices=(1,2), help="number of cost heads; one avoids a min cost ensemble")
    parser.add_argument("--ood-objective", choices=("legacy", "margin", "conditional"), default="legacy",
                        help="legacy full-batch dual, dual conditional on OOD, or experimental finite margin")
    parser.add_argument("--cost-backup", choices=("legacy", "bounded"), default="legacy",
                        help="whether to restrict only the next raw first-event TD value to [0,1]")
    parser.add_argument("--checkpoint-at", type=int, nargs="*", default=[],
                        help="also save deployment weights at these intermediate updates")
    parser.add_argument("--behavior-warmup", type=int, default=0, metavar="UPDATES",
                        help="optional experimental policy-only BC initialization; not counted as CPQ steps")
    parser.add_argument("--init-method", choices=("nll", "action-mse"), default="nll",
                        help="fit deterministic mean in action space or fit pre-squash likelihood; warmup only")
    parser.add_argument("--init-average", type=int, default=0,
                        help="optional: average every 50th behavior-initializer weight over its last N updates")
    parser.add_argument("--recovery-weight", type=float, default=0.,
                        help="experimental imitation only for rejected proposals with a passing, cost-zero logged action")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
