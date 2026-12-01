"""Contracts for our first-event dataset, both deployment rules, and portable checkpoints."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from baseline672 import caps_iql as caps, gdcbf as gdc
from baseline672.drive import drive_episode
from baseline672.offline_control import FORMAT, Replay


def test_caps_uses_negative_cost_and_respects_true_termination_not_timeouts():
    # one success, one failure, one timeout with a usable last observation
    r, c, end = torch.ones(3), torch.tensor([0., 1., 0.]), torch.tensor([1., 1., 0.])
    qr, qnc = caps.critic_targets(r, c, end, 2 * r, -3 * r, .5, .1)
    torch.testing.assert_close(qr, torch.tensor([.1, .1, 1.1]))
    torch.testing.assert_close(qnc, torch.tensor([0., -1., -1.5]))


def test_caps_weights_budget_and_selection():
    wr = torch.zeros(2, requires_grad=True)
    wc = torch.full((2,), float(np.log(3)))
    weights = caps.head_weights(wr, wc, heads=4, beta=1.)
    torch.testing.assert_close(weights, torch.tensor([[1., 3., 5., 3.]]).expand(2, -1))
    assert not weights.requires_grad
    limit = caps.discounted_budget(.05, .99, 1000)
    assert limit == pytest.approx(.00499978414)
    assert caps.discounted_budget(.05, .99, 1) == pytest.approx(.05)
    assert caps.discounted_budget(-.95, .99, 999) == 0
    # Highest reward among strictly feasible heads; equality does not pass.
    rewards = torch.tensor([100., 2., 4., 3.])
    costs = torch.tensor([.01, .001, .004, .03])
    assert caps.choose_head(rewards, costs, limit) == (2, False)
    assert caps.choose_head(rewards, costs, .001) == (1, True)


def test_signed_barrier_and_reward_gate_are_not_raw_cost():
    raw = torch.tensor([0., 1., 0., 0.])
    h = gdc.signed_labels(raw, 25.)
    assert raw.tolist() == [0., 1., 0., 0.]
    assert h.tolist() == [-1., 25., -1., -1.]
    # True success/failure stop; timeout bootstraps; max barrier never below current h.
    end = torch.tensor([1., 1., 0., 0.])
    future = torch.tensor([9., 99., 3., -4.])
    assert gdc.smooth_target(h, future, end, .5).tolist() == [-1., 25., 1., -1.]
    gate = torch.tensor([0., 3., -2., .5])
    torch.testing.assert_close(gdc.reward_target(torch.ones(4), future, end, gate, .5, -.1),
                               torch.tensor([1., -3.2, 2.5, -.7]))


def test_gdcbf_selects_smallest_worst_twin_barrier_not_safest_single_critic():
    idx, value = gdc.choose_candidate(torch.tensor([[-9., -.3, -.5], [2., -.4, .1]]))
    assert idx == 1 and value == pytest.approx(-.3)
    with pytest.raises(ValueError):
        gdc.choose_candidate(torch.zeros(3, 2))


def test_ddpm_extra_steps_repeat_only_t0_and_do_not_change_seeded_input():
    model = gdc.DiffusionActor(8, 3)
    seen = []
    hook = model.register_forward_pre_hook(lambda net, args: seen.append(int(args[2][0])))
    try:
        s = torch.zeros(4, 35)
        a = model.sample(s, torch.Generator().manual_seed(12), .25, 2)
        assert seen == [2, 1, 0, 0, 0] and a.shape == (4, 2) and a.abs().max() <= 1
        seen.clear()
        b = model.sample(s, torch.Generator().manual_seed(12), .25, 2)
        torch.testing.assert_close(b, a)
    finally:
        hook.remove()


@pytest.mark.parametrize("algorithm", [caps, gdc], ids=["caps-iql", "gdcbf"])
@pytest.mark.parametrize("tuned", [False, True], ids=["default", "scaled"])
def test_train_save_and_reload_actual_action(tmp_path, algorithm, tuned):
    torch.set_num_threads(1)
    torch.manual_seed(16)
    rng = np.random.default_rng(16)
    episodes = []
    for j in range(3):
        s = rng.standard_normal((7, 35)).astype(np.float32)
        s[:, 0] = 1.  # constant input must not produce NaNs when standardized
        episodes.append(dict(states=s, actions=rng.uniform(-1, 1, (6, 2)), rewards=np.ones(6) * j,
                             costs=np.array([0, 0, 0, 0, 0, int(j == 1)]),
                             terminated=np.array([0, 0, 0, 0, 0, int(j != 2)]),
                             truncated=np.array([0, 0, 0, 0, 0, int(j == 2)])))
    replay = Replay(episodes)
    args = SimpleNamespace(hidden_dim=16, heads=4, cost_limit=.05, gamma=.99, candidates=4,
                           diffusion_steps=3, barrier_scale=25., device="cpu")
    if tuned:
        args.normalize_states, args.std_floor, args.sampling_temperature = True, .03, .25
    net, update, cfg = algorithm.factory(args, replay, episodes)
    modules = [net.actor, net.q[0], net.q[1]] if algorithm is caps else [net.actor, net.qh, net.qr]
    before = [[p.detach().clone() for p in m.parameters()] for m in modules]
    for _ in range(3):
        metrics = update(replay.sample(rng, 32, "cpu"))
        assert all(torch.isfinite(v).item() for v in metrics.values())
    assert all(any(not torch.equal(p, b) for p, b in zip(m.parameters(), old))
               for m, old in zip(modules, before))
    target_q = net.fixed_q if algorithm is caps else net.fixed_h
    assert all(p.grad is None for p in target_q.parameters())
    if algorithm is gdc:
        assert cfg["reward_factor"] == pytest.approx(1000 / 12)
        assert net.normalized(torch.ones(1, 35))[0, 0] == 0.
        if tuned:
            assert net.scale[0].item() == pytest.approx(.03)
    elif tuned:
        assert replay.arrays[0][:, 0].max() == 0 and cfg["normalization"]["scale"][0] == pytest.approx(.03)
    path = tmp_path / "policy.pt"
    torch.save(dict(format=FORMAT, algorithm=algorithm.NAME, config=cfg, seed=5,
                    weights=net.state_dict()), path)
    policy = algorithm.Policy(net, cfg, "cpu") if algorithm is caps else algorithm.Policy(net, cfg, "cpu", 5)
    restored = algorithm.load_policy(path, "cpu")
    obs = {"state": episodes[0]["states"][0]}
    for _ in range(2):  # reproduce the full random sequence as well as a single action
        a = policy.act(obs)
        np.testing.assert_array_equal(a, restored.act(obs))
        assert a.shape == (2,) and np.abs(a).max() <= 1
        policy.observe(a, 1., 0.)
        restored.observe(a, 1., 0.)
    if algorithm is caps:
        restored.observe(a, 0., 1.)
        assert restored.spent == 1.
        restored.configure(75)
        assert restored.budget == .05 and restored.steps == restored.spent == 0
        assert sum(restored.counts) == 0
    else:
        restored.seed_episode(5)
        policy.seed_episode(5)
        np.testing.assert_array_equal(policy.act(obs), restored.act(obs))
    with pytest.raises(ValueError):
        (caps if algorithm is gdc else gdc).load_policy(path)


def test_dense_environment_penalty_never_spends_accident_budget_or_stops_episode():
    class Env:
        def reset(self, force_seed):
            self.t = 0
            return {}

        def step(self, a):
            self.t += 1
            return {}, 2., False, dict(raw_action=a, crash_vehicle=self.t == 2, cost=.3)

    class Agent:
        def reset(self):
            self.costs = []

        def act(self, obs):
            return np.zeros(2)

        def observe(self, a, r, c):
            self.costs.append(c)

    agent = Agent()
    row = drive_episode(Env(), agent, 1, 3)
    assert agent.costs == [0., 1.] and row["steps"] == 2 and row["outcome"] == "collision"
    assert row["cost"] == 1. and row["env_cost"] == pytest.approx(.6)
