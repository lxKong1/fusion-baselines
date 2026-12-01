from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from baseline672.cpq_actor_mc import score_loss, update_mc
from baseline672.cpq_local_actor import LocalActor
from baseline672.cpq_policy import (DeploymentPolicy, Offline672CPQ, Replay, load_policy,
                                    prefit_critics, save_policy, warm_start_behavior)
from baseline672.cpq_support import (action_space_init_loss, fit_support, latent_kl,
                                     read_terminal_probe, standardize_replay, terminal_probe)


def toy():
    torch.manual_seed(4)
    m = Offline672CPQ(35, 2, 1., [12], [12], vae_hidden_sizes=8)
    m.setup_optimizers(1e-4, 1e-4, 1e-5, 1e-4)
    rng = np.random.default_rng(2)
    ep = dict(states=rng.normal(size=(33,35)), actions=rng.uniform(-1,1,(32,2)),
              rewards=np.zeros(32), costs=np.zeros(32), terminated=np.arange(32)==31, truncated=np.zeros(32))
    return m, Replay([ep])


def test_vae_calibration_freezes_only_detector_and_preserves_rng():
    m, replay = toy()
    s, _, a, *_ = replay.arrays
    rng = torch.get_rng_state()
    before = deepcopy(m.actor.state_dict())
    d, report = fit_support(m, replay, steps=4, quantile=.75, seed=1, batch=8)
    v = latent_kl(m.vae, torch.from_numpy(s), torch.from_numpy(a))
    assert d == pytest.approx(torch.quantile(v, .75).item())
    assert report["logged_ood_fraction"] == .25 and report["calibration_n"] == len(s)
    assert all(not p.requires_grad for p in m.vae.parameters())
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(v, before[k]) for k, v in m.actor.state_dict().items())
    m.support_threshold = 1e6
    assert not m.candidate_set(torch.from_numpy(s))[2].any()


def test_normalization_same_for_transition_targets_and_deployment(tmp_path):
    m, replay = toy()
    raw = replay.arrays[0].copy()
    norm = standardize_replay(replay)
    np.testing.assert_allclose(replay.arrays[0][1:], replay.arrays[1][:-1], atol=0)
    expected = DeploymentPolicy(m.actor, "cpu").act(dict(state=replay.arrays[0][0]))
    f = tmp_path / "norm.pt"
    save_policy(f, m, dict(a_hidden_sizes=[12], state_normalizer=norm), 1, {})
    np.testing.assert_allclose(load_policy(f).act(dict(state=raw[0])), expected, atol=1e-7)


def test_optional_control_mask_applies_to_both_training_frames_and_deployment():
    m, replay = toy()
    raw = replay.arrays[0][0].copy()
    config = standardize_replay(replay, True)
    assert all(not np.any(v[:, 4:7]) for v in replay.arrays[:2])
    p = DeploymentPolicy(m.actor, "cpu", config)
    expected = p.act(dict(state=raw))
    raw[4:7] += 10
    np.testing.assert_array_equal(expected, p.act(dict(state=raw)))


def test_score_gradient_recovers_hard_gate_probability_with_constant_reward():
    # E[I(z<0)], z ~ Normal(mu,1), derivative at mu=0 is -1/sqrt(2*pi).
    # Pathwise reward derivative without accounting for this boundary is zero.
    mu = torch.zeros((), requires_grad=True)
    torch.manual_seed(3)
    z = torch.randn(8, 8192)
    loss = score_loss(torch.distributions.Normal(mu, 1.).log_prob(z), (z < 0).float())
    loss.backward()
    assert mu.grad.item() == pytest.approx(1 / np.sqrt(2 * np.pi), abs=.012)


@pytest.mark.parametrize("mode", ["score", "pathwise"])
def test_mc_draw_denominator_and_no_critic_gradient(mode):
    m, replay = toy()
    s, _, a, *_ = replay.sample(np.random.default_rng(0), 8, "cpu")
    m.q_thres = 1e6
    _, st = update_mc(m, s, 4, mode, True, a)
    assert st["actor_pass_n"] == st["sample_pass_n"] == st["actor_draw_n"] == 32
    assert st["record_pass_n"] == 8
    assert all(p.grad is None for p in m.critic.parameters())


def test_local_actions_and_checkpoint_use_physical_actions_everywhere(tmp_path):
    m, replay = toy()
    r = [.04, .20]
    s, _, a, *_ = replay.sample(np.random.default_rng(1), 12, "cpu")
    baseline = m.actor(s, True, False)[0].detach()
    m.actor = LocalActor(m.actor, [12], r)
    m.actor_optim = torch.optim.Adam((p for p in m.actor.parameters() if p.requires_grad), lr=.001)
    torch.testing.assert_close(m.actor(s, True, False)[0], baseline)
    physical = m.actor.from_latent(s, torch.randn((64, len(s), 2)) * 10)
    assert (physical.abs() <= 1.).all()
    assert ((physical - baseline).abs() <= torch.tensor(r) + 1e-6).all()
    _, candidates, _ = m.candidate_set(s)
    assert ((candidates.reshape(-1, len(s), 2) - baseline).abs() <= torch.tensor(r) + 1e-6).all()
    m.q_thres = 1e6
    before = deepcopy(m.actor.anchor.state_dict())
    update_mc(m, s, 8, "score", True, a)
    assert all(torch.equal(v, before[k]) for k, v in m.actor.anchor.state_dict().items())
    assert not torch.equal(m.actor(s, True, False)[0], baseline)
    expected = DeploymentPolicy(m.actor, "cpu").act(dict(state=s[0].numpy()))
    output = tmp_path/"local.pt"
    save_policy(output, m, dict(a_hidden_sizes=[12], policy_radius=r), 1, {})
    np.testing.assert_array_equal(load_policy(output).act(dict(state=s[0].numpy())), expected)


def test_init_mean_regresses_physical_action_not_unbounded_inverse_tanh():
    m, _ = toy()
    s = torch.randn(8,35)
    a = torch.tensor([[1., -1.]]*8)
    loss = action_space_init_loss(m.actor, s, a)
    want = (m.actor(s, True, False)[0] - a).square().mean()
    got = torch.autograd.grad(loss, m.actor.mu_layer.weight)[0]
    torch.testing.assert_close(got, torch.autograd.grad(want, m.actor.mu_layer.weight)[0])
    assert torch.isfinite(loss)


def test_terminal_audit_only_includes_actual_terminal_actions_and_scores_ties(monkeypatch):
    m, replay = toy()
    replay.arrays[4][-1] = 1
    replay.arrays[5][-2] = 1
    probe = terminal_probe(replay, "cpu")
    assert probe[2].tolist() == [0,1]
    monkeypatch.setattr(m.cost_critic, "predict", lambda x, y: (torch.ones(2), None))
    assert read_terminal_probe(m, probe)["terminal_auc"] == .5


def test_prefit_only_critics_and_dual_learn():
    m,replay = toy()
    m.support_threshold = .1
    before = deepcopy(m.state_dict())
    rng = torch.get_rng_state()
    prefit_critics(m, replay, SimpleNamespace(seed=1, device="cpu", batch_size=16, critic_warmup=4))
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(v, before[k]) for k, v in m.state_dict().items() if k.startswith(("vae.", "actor.")))
    assert any(not torch.equal(v, before[k]) for k, v in m.state_dict().items() if k.startswith("cost_critic."))


def test_prefit_online_detector_learns_without_changing_actor_or_rng():
    m, replay = toy()
    assert m.support_threshold is None
    before, rng = deepcopy(m.state_dict()), torch.get_rng_state()
    prefit_critics(m, replay, SimpleNamespace(seed=2, device="cpu", batch_size=16, critic_warmup=4))
    assert torch.equal(rng, torch.get_rng_state())
    after = m.state_dict()
    assert all(torch.equal(v, before[k]) for k, v in after.items() if k.startswith("actor."))
    for prefix in ("critic.", "cost_critic.", "vae."):
        assert any(not torch.equal(v, before[k]) for k, v in after.items() if k.startswith(prefix))


def test_conditional_ood_depends_on_selected_actions_not_mask_frequency(monkeypatch):
    m, _ = toy()
    m.ood_objective = "conditional"
    q = torch.tensor([.8, .2, 10.], requires_grad=True)
    monkeypatch.setattr(m.cost_critic, "predict", lambda s, a: (q, None))
    value, loss = m.ood_terms(None, None, torch.tensor([True, True, False]))
    assert value.item() == pytest.approx(.5)
    torch.testing.assert_close(torch.autograd.grad(loss, q)[0], torch.tensor([-.5, -.5, 0.]))
    value, loss = m.ood_terms(None, None, torch.zeros(3, dtype=torch.bool))
    assert value.item() == loss.item() == 0.


def test_behavior_init_average_matches_the_two_snapshots_and_syncs_target():
    m, replay = toy()
    def trained(n, tail):
        net = deepcopy(m)
        warm_start_behavior(net, replay, SimpleNamespace(behavior_warmup=n, seed=3, batch_size=12,
                            device="cpu", init_method="action-mse", init_average=tail))
        return net
    first, last, avg = trained(50, 0), trained(100, 0), trained(100, 100)
    for a, b, c, t in zip(first.actor.parameters(), last.actor.parameters(),
                          avg.actor.parameters(), avg.actor_old.parameters()):
        torch.testing.assert_close(c, (a + b) / 2)
        assert torch.equal(c, t)
