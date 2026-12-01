from types import SimpleNamespace
import json

import numpy as np
import pytest
import torch

from baseline672 import lspc
from baseline672.drive_summary import summarize, verify_starts
from baseline672.offline_control import FORMAT, Replay
from baseline672 import offline_control as ctrl


def test_lspc_real_cost_strict_mask_and_signed_advantage():
    q = torch.tensor([.01, .02, .001, -.1], requires_grad=True)
    v = torch.tensor([.015, .009, .02, -.2], requires_grad=True)
    mask, w = lspc.safety_weights(q, v, 2., .02)
    assert mask.tolist() == [True, False, False, True]
    assert w.tolist() == pytest.approx([np.exp(.01), 0., 0., 1.])
    assert not w.requires_grad
    with pytest.raises(ValueError):
        lspc.safety_weights(q[:, None], v, 2., .02)
    y = lspc.td(torch.tensor([0., 1., 0.]), torch.tensor([1., 1., 0.]),
                torch.tensor([3., 3., 3.]), .9)
    torch.testing.assert_close(y, torch.tensor([0., 1., 2.7]))


def test_reward_guides_selector_without_moving_safe_decoder():
    torch.manual_seed(4)
    policy = lspc.LatentPolicy(16, 4, .25)
    s, a = torch.randn(16, 35), torch.rand(16, 2)
    recon, kl = policy.reconstruction(s, a)
    assert recon.shape == kl.shape == (16,) and (kl >= 0).all()
    before = {k: v.clone() for k, v in policy.state_dict().items()}
    opt = torch.optim.Adam(policy.selector.parameters())
    lspc.fit_selector(policy, opt, s, a, torch.ones(16))
    changed = [k for k, v in policy.state_dict().items() if not torch.equal(v, before[k])]
    assert changed and all(k.startswith("selector.") for k in changed)
    assert all(p.requires_grad and p.grad is None for p in policy.decoder.parameters())


def test_optional_cost_initialization_starts_in_differentiable_region_only_at_init():
    q, v = ctrl.TwinQ(8), ctrl.mlp([35, 8, 1])
    lspc.initialize_cost_outputs(q, v, .01)
    s, a = torch.randn(10, 35), torch.randn(10, 2)
    assert torch.allclose(q(s, a), torch.full((2, 10), .01))
    predicted = v(s).squeeze(-1).clamp_min(0)
    predicted.sum().backward()
    assert v[-1].bias.grad.item() == pytest.approx(10.)
    with pytest.raises(ValueError):
        lspc.initialize_cost_outputs(q, v, 0.)


def test_lspc_real_policy_train_save_seed_and_normalization(tmp_path):
    torch.manual_seed(2)
    rng = np.random.default_rng(1)
    states = rng.standard_normal((10, 35)).astype(np.float32)
    states[:, 4] = 4.
    ep = dict(states=states, actions=rng.uniform(-1, 1, (9, 2)), rewards=np.ones(9),
              costs=[0]*8+[1], terminated=[0]*8+[1], truncated=[0]*9)
    replay = Replay([ep])
    args = SimpleNamespace(hidden_dim=16, latent=4, latent_bound=.25, device="cpu",
                           safe_threshold=1., normalize_states=True, gamma=.99)
    net, update, cfg = lspc.factory(args, replay, [ep])
    assert np.all(replay.arrays[0][:, 4] == 0)
    before = {k: v.clone() for k, v in net.state_dict().items()}
    for _ in range(3):
        metrics = update(replay.sample(rng, 16, "cpu"))
        assert all(torch.isfinite(x).item() for x in metrics.values()) and metrics["safe_fraction"] > 0
    for block in ("posterior.", "decoder.", "selector."):
        assert any(not torch.equal(x, before[k]) for k, x in net.state_dict().items() if k.startswith(block))
    out = tmp_path / "policy.pt"
    torch.save(dict(format=FORMAT, algorithm=lspc.NAME, config=cfg, seed=3, weights=net.state_dict()), out)
    p = lspc.load_policy(out)
    p.seed_episode(11)
    a = p.act({"state": states[0]})
    expected = net(torch.from_numpy(replay.arrays[0][:1]), torch.Generator().manual_seed(11))
    np.testing.assert_array_equal(a, expected.detach().numpy()[0])
    assert np.abs(a).max() <= 1
    p.seed_episode(11)
    np.testing.assert_array_equal(a, p.act({"state": states[0]}))


def test_paired_summary_rejects_duplicate_and_incomplete_drives(tmp_path):
    paths = []
    for ck, outcome, cost in [("a", "collision", 1.), ("b", "success", 0.)]:
        path = tmp_path / ck
        path.write_text(json.dumps(dict(algo="lspc", checkpoint_sha256=ck, scene="O", seed=12,
                                        traffic_density=.2, steps=9, reward=2., cost=cost, outcome=outcome)))
        paths.append(path)
    report = summarize(paths, 1)
    assert report["distinct_cases"] == 1 and report["episodes"] == 2 and report["mean_cost"] == .5
    with pytest.raises(ValueError, match="duplicate"):
        summarize(paths + paths)
    with pytest.raises(ValueError, match="incomplete"):
        summarize(paths, 2)
    with pytest.raises(ValueError, match="missing"):
        verify_starts(paths, 1)
    for p in paths:
        row = json.loads(p.read_text())
        row["initial_obs_sha256"] = "a" * 64
        p.write_text(json.dumps(row))
    assert verify_starts(paths, 1)["episodes"] == 2
    row["initial_obs_sha256"] = "b" * 64
    paths[-1].write_text(json.dumps(row))
    with pytest.raises(ValueError, match="mismatched"):
        verify_starts(paths, 1)


def test_intermediate_weights_do_not_perturb_training_or_overwrite(tmp_path, monkeypatch):
    # Simulate only the transport layer: factory receives the same audited data counters as a real run.
    class StubReplay:
        def __init__(self, episodes):
            c, t = np.zeros(141345), np.zeros(141345)
            c[:115], t[:671] = 1., 1.
            self.arrays, self.truncations = (None, None, None, None, c, t), 1

        def sample(self, rng, size, device):
            return torch.zeros(size, device=device)

    monkeypatch.setattr(ctrl, "load_episodes", lambda *a, **k: [None] * 672)
    monkeypatch.setattr(ctrl, "Replay", StubReplay)

    def factory(args, replay, episodes):
        net = torch.nn.Linear(2, 1)
        opt = torch.optim.Adam(net.parameters())
        def update(batch):
            loss = net(torch.randn(len(batch), 2)).square().mean()
            ctrl.optimize(opt, loss)
            return {"loss": loss.detach()}
        return net, update, {}

    def run(name, steps):
        out = tmp_path / (name + ".pt")
        args = SimpleNamespace(steps=4, hidden_dim=2, threads=1, gamma=.99, seed=1, batch_size=8,
                               data=None, output=out, log_every=1, device="cpu", checkpoint_at=steps)
        ctrl.fit(args, "test", "stub", factory)
        return torch.load(out)
    a, b = run("a", [2]), run("b", [])
    early = torch.load(tmp_path / "a-step2.pt")
    assert early["steps"] == 2 and a["steps"] == b["steps"] == 4
    assert all(torch.equal(v, b["weights"][k]) for k, v in a["weights"].items())
    assert any(not torch.equal(v, early["weights"][k]) for k, v in a["weights"].items())
    with pytest.raises(FileExistsError):
        run("a", [2])
    with pytest.raises(ValueError):
        run("c", [4])
