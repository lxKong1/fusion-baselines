import json

import numpy as np
import pytest

from baseline672 import bcrl
from baseline672.bcrl_train import Dataset
from baseline672.data import MANIFEST_SHA256


def test_transition_alignment_and_first_event():
    def episode(start, timeout):
        return dict(states=np.full((3, 35), start) + np.arange(3)[:, None],
                    actions=np.zeros((2, 2)), rewards=np.array([.1, .2]),
                    costs=np.array([0, int(not timeout)]),
                    terminated=np.array([False, not timeout]), truncated=np.array([False, timeout]))
    d = Dataset([episode(0, False), episode(10, True)]).get_dataset()
    np.testing.assert_array_equal(d["observations"][:, 0], [0, 1, 10, 11])
    np.testing.assert_array_equal(d["next_observations"][:, 0], [1, 2, 11, 12])
    np.testing.assert_array_equal(d["terminals"], [0, 1, 0, 0])
    np.testing.assert_array_equal(d["timeouts"], [0, 0, 0, 1])
    np.testing.assert_array_equal(d["costs"], [0, 1, 0, 0])


def test_author_budget_floor_and_scaling():
    raw = [bcrl.initial_budget(v, 1000) for v in (.05, .1, .5)]
    np.testing.assert_array_equal(bcrl.switch_budget(raw, 1., 100.), [1, 1, 1])
    np.testing.assert_allclose(bcrl.switch_budget(raw, .001, 100.), [5, 10, 50], rtol=1e-6)
    assert bcrl.switch_budget(2, .001, 100) == 100
    with pytest.raises(ValueError):
        bcrl.initial_budget(-.1, 1000)


def test_gate_equality_episode_reset_and_counts(monkeypatch):
    meta = dict(algorithm="bcrl-det", manifest=MANIFEST_SHA256, gamma=.99,
                cost_scale=.001, max_budget=100, raw_budget=.05)
    p = bcrl.Policy(dict(metadata=json.dumps(meta), mean=np.zeros(35), std=np.ones(35)))
    obs = dict(state=np.zeros(35))
    limit = bcrl.switch_budget(p.initial, .001, 100)
    monkeypatch.setattr(p, "_cost", lambda x: np.array([[limit]]))
    monkeypatch.setattr(p, "_means", lambda x, i: np.full((len(x), 2), .25 if i == 0 else -.25))
    np.testing.assert_array_equal(p.act(obs), [-.25, -.25])
    p.configure(1000, .5)
    np.testing.assert_array_equal(p.act(obs), [.25, .25])
    p.observe(None, 0., 0.)
    assert p.remaining == p.initial
    with pytest.raises(ValueError):
        p.observe(None, 0., .2)
    p.observe(None, 0., 1.)
    assert p.remaining == 0.
    assert p.episode_metrics()["task_steps"] == 1
    p.reset()
    assert p.remaining == p.initial and p.episode_metrics()["task_steps"] == 0
    assert p.episode_metrics()["safe_steps"] == 0
