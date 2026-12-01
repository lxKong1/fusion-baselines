import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from baseline672.cpq_core import logged_action_nll
from baseline672.cpq_report import driving
from baseline672.cpq_policy import (
    DeploymentPolicy, Offline672CPQ, Replay, cost_target, load_policy, ood_margin_loss, save_policy,
    warm_start_behavior,
)


def small():
    torch.manual_seed(14)
    m = Offline672CPQ(35, 2, 1., [8], [8], vae_hidden_sizes=8,
                      sample_action_num=5, num_q=2, num_qc=2)
    m.setup_optimizers(1e-3, 1e-3, 1e-3, 1e-3)
    return m


def episode(base, terminal):
    return dict(states=np.repeat((np.arange(4)+base)[:, None], 35, axis=1),
                actions=np.zeros((3, 2)), rewards=np.array([0., 0., 2.]),
                costs=np.array([0., 0., float(terminal)]),
                terminated=np.array([False, False, terminal]),
                truncated=np.array([False, False, not terminal]))


def test_replay_keeps_episode_alignment_and_timeout_bootstrap():
    replay = Replay([episode(0, True), episode(40, False)])
    s, ns, a, r, c, d = replay.arrays
    assert s[:, 0].tolist() == [0, 1, 2, 40, 41, 42]
    assert ns[:, 0].tolist() == [1, 2, 3, 41, 42, 43]
    assert np.flatnonzero(c).tolist() == np.flatnonzero(d).tolist() == [2]
    assert r[-1] == 2
    backup = cost_target(torch.from_numpy(c), torch.from_numpy(d), torch.ones(6), .9)
    assert torch.allclose(backup, torch.tensor([.9, .9, 1., .9, .9, .9]))
    with pytest.raises(ValueError):
        cost_target(torch.tensor(c)[:, None], torch.tensor(d), torch.ones(6), .9)


def test_ood_cost_has_grad_only_for_online_critic_with_legal_actions():
    model = small()
    s, a, selected = model.candidate_set(torch.randn(32, 35))
    assert a.shape == (160, 2) and (a.abs() <= 1.).all()
    assert 0 < selected.sum() < len(selected)
    loss = model.ood_cost(s, a, selected)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0. for p in model.cost_critic.parameters())
    for module in (model.actor, model.vae, model.cost_critic_old):
        assert all(p.grad is None for p in module.parameters())


def test_updates_and_checkpoint_reproduction(tmp_path):
    model = small()
    s, ns = torch.randn(16, 35), torch.randn(16, 35)
    a, r, c, terminal = torch.zeros(16, 2), torch.randn(16), torch.ones(16), torch.ones(16)
    for loss, stats in (model.vae_loss(s, a), model.critic_loss(s, ns, a, r, terminal),
                        model.cost_critic_loss(s, ns, a, c, terminal), model.actor_loss(s)):
        assert torch.isfinite(loss).item() and all(np.isfinite(v) for v in stats.values())
    model.sync_weight()
    obs = {"state": s[0].numpy()}
    expected = DeploymentPolicy(model.actor, "cpu").act(obs)
    path = tmp_path/"cpq.pt"
    save_policy(path, model, {"a_hidden_sizes": [8]}, 1, {})
    restored = load_policy(path, "cpu")
    np.testing.assert_array_equal(restored.act(obs), expected)
    assert expected.shape == (2,) and np.all(np.abs(expected) <= 1.)
    with pytest.raises(FileExistsError):
        save_policy(path, model, {"a_hidden_sizes": [8]}, 1, {})
    with pytest.raises(ValueError):
        restored.act({"state": np.zeros(36)})


def test_critic_audit_is_optional_and_does_not_change_policy_or_rng(tmp_path):
    from baseline672.cpq_fork_audit import values
    m = small()
    cfg = dict(a_hidden_sizes=[8], c_hidden_sizes=[8], num_q=2, num_qc=2)
    x, a = torch.randn(7, 35), torch.randn(7, 2).tanh()
    rng = torch.get_rng_state()
    plain, audit = tmp_path/"plain.pt", tmp_path/"audit.pt"
    save_policy(plain, m, cfg, 3, {})
    save_policy(audit, m, dict(cfg, save_value_audit=True), 3, {})
    assert torch.equal(rng, torch.get_rng_state())
    p, q = torch.load(plain), torch.load(audit)
    assert "value_audit" not in p
    assert all(torch.equal(v, q["actor_state"][k]) for k, v in p["actor_state"].items())
    assert all(torch.equal(old.predict(x, a)[0], new.predict(x, a)[0])
               for old, new in zip((m.critic, m.cost_critic), values(q)))


def test_single_step_fork_replays_prefix_and_uses_feedback_after_action():
    from baseline672.cpq_fork_audit import probe
    class Env:
        def obs(self):
            return {"state": np.full(35, self.v, np.float32), "lidar": np.zeros(8)}
        def reset(self, force_seed):
            self.v, self.n = 0., 0
            return self.obs()
        def step(self, a):
            self.n += 1
            self.v += float(a.sum())
            return self.obs(), self.v, self.n == 4, dict(raw_action=a, crash=False, arrive_dest=self.n == 4)
    class Policy:
        norm = None
        def act(self, obs):
            return np.array([obs["state"][0], 0.], np.float32)
        def reset(self): pass
        def observe(self, *args): pass
    class Q:
        def predict(self, x, a): return a.sum(1), []
    payload = {"config": {"gamma": .5, "q_threshold": .1}}
    row = probe(Env(), Policy(), [Q(), Q()], payload, 12, 1, 10)
    plus = row["pairs"][0]["plus"]
    # After +.08 the same reactive policy selects +.08 then +.16.
    assert plus["discounted_return"] == pytest.approx(.08 + .5*.16 + .25*.32)
    assert plus["steps"] == 3 and plus["outcome"] == "success"
    assert row["pairs"][1]["minus"]["passes"] and not row["pairs"][1]["plus"]["passes"]


def test_finite_margin_stops_pushing_only_after_margin():
    q = torch.tensor([.2, 1.8, -.7, .5], requires_grad=True)
    m = torch.tensor([True, True, False, True])
    loss = ood_margin_loss(q, m, 1.5)
    assert loss.item() == pytest.approx((1.3 + 1.) / 4)
    loss.backward()
    torch.testing.assert_close(q.grad, torch.tensor([-.25, 0., 0., -.25]))
    assert ood_margin_loss(q, ~torch.ones_like(m), 1.5).item() == 0.


def test_bound_only_continuation_of_real_first_event_targets():
    c, done = torch.tensor([0., 0., 1., 0.]), torch.tensor([0., 0., 1., 1.])
    next_q = torch.tensor([20., -.5, 20., 20.])
    got = cost_target(c, done, next_q, .99, bounded=True)
    torch.testing.assert_close(got, torch.tensor([.99, 0., 1., 0.]))
    assert next_q[0] == 20.  # do not clip the Qc used to reject unsupported actions
    assert cost_target(c, done, next_q, .99)[0].item() == pytest.approx(19.8)


def test_gate_audit_matches_actual_actions_and_preserves_rng_and_weights():
    from copy import deepcopy
    model = small()
    control = deepcopy(model)
    s, a = torch.randn(32, 35), torch.zeros(32, 2)
    torch.manual_seed(370)
    _, before = control.actor_loss(s)
    end_rng = torch.get_rng_state()
    torch.manual_seed(370)
    _, after = model.actor_loss(s, track_gate=True, audit_actions=a)
    assert after["loss/actor_loss"] == before["loss/actor_loss"]
    assert after["sample_pass_n"] == after["actor_pass_n"]
    assert torch.equal(torch.get_rng_state(), end_rng)
    assert all(torch.equal(p, q) for p, q in zip(model.actor.parameters(), control.actor.parameters()))


def test_recovery_only_on_rejected_proposal_with_passing_clean_record(monkeypatch):
    model = small()
    model.q_thres = 1.
    states, actions = torch.randn(4, 35), torch.tensor([[1., -1.]] * 4)
    costs = torch.tensor([0., 0., 1., 0.])
    # 0: eligible; 1: logged action also rejected; 2: observed incident;
    # 3: the actual proposal already contributes to the original reward loss.
    seq = iter([torch.tensor([2., 2., 2., 0.]), torch.tensor([0., 2., 0., 0.])])
    monkeypatch.setattr(model.cost_critic, "predict", lambda s, a: (next(seq), None))
    expected = logged_action_nll(model.actor, states, actions)[0].item() / len(costs)
    _, stats = model.actor_loss(states, track_gate=True, recovery=(actions, costs, 1.))
    assert stats["actor_pass_n"] == stats["recovery_n"] == 1
    assert stats["loss/actor_recovery"] == pytest.approx(expected)
    assert stats["loss/actor_loss"] == pytest.approx(expected + stats["loss/actor_reward"])


def test_all_rejected_without_eligible_record_gives_no_manufactured_recovery(monkeypatch):
    model = small()
    states, actions = torch.randn(4, 35), torch.ones(4, 2)
    before = [p.detach().clone() for p in model.actor.parameters()]
    monkeypatch.setattr(model.cost_critic, "predict", lambda s, a: (torch.full((4,), 10.), None))
    _, stats = model.actor_loss(states, track_gate=True, recovery=(actions, torch.zeros(4), 1.))
    assert stats["actor_pass_n"] == stats["recovery_n"] == 0
    assert stats["loss/actor_loss"] == 0.
    assert all(torch.equal(p, q) for p, q in zip(before, model.actor.parameters()))


def test_optional_behavior_warmup_only_changes_policy_and_its_target():
    model = small()
    replay = Replay([episode(0, True), episode(40, False)])
    before = {k: v.clone() for k, v in model.state_dict().items()}
    rng_before = torch.get_rng_state()
    warm_start_behavior(model, replay, SimpleNamespace(seed=2, batch_size=8, device="cpu", behavior_warmup=2))
    assert torch.equal(rng_before, torch.get_rng_state())
    assert any(not torch.equal(v, before[k]) for k, v in model.state_dict().items() if k.startswith("actor."))
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items()
               if not k.startswith(("actor.", "actor_old.")))
    assert all(torch.equal(p, q) for p, q in zip(model.actor.parameters(), model.actor_old.parameters()))


def test_summary_rejects_incomplete_or_mixed_episodes(tmp_path):
    out = tmp_path / "test.jsonl"
    row = dict(seed=0, scene="O", traffic_density=.2, checkpoint_sha256="same", outcome="timeout")
    for rows in ([row], [row, row], [row, dict(row, seed=1, traffic_density=.3)],
                 [row, dict(row, seed=1, checkpoint_sha256="other")]):
        out.write_text("\n".join(json.dumps(r) for r in rows))
        with pytest.raises(ValueError):
            driving(out, 2)
    out.write_text("\n".join(json.dumps(r) for r in (row, dict(row, seed=1, outcome="success"))))
    settings, counts = driving(out, 2)
    assert settings == (("O", .2), (0, 1)) and counts == dict(timeout=1, success=1)
