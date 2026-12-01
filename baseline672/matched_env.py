"""Independent fresh simulator per seed for paired evaluation (optional)."""
from copy import deepcopy
import hashlib
import random

import numpy as np


class RebuildOnReset:
    def __init__(self, factory, config):
        self.factory, self.config, self.env = factory, config, None

    def reset(self, force_seed):
        self.close()
        random.seed(force_seed)
        np.random.seed(force_seed)
        self.env = self.factory(deepcopy(self.config))
        obs = self.env.reset(force_seed=force_seed)
        h = hashlib.sha256()
        for key in ("state", "lidar"):
            h.update(np.asarray(obs[key], dtype="<f4").tobytes())
        self.initial_obs_sha256 = h.hexdigest()
        return obs

    def step(self, a):
        return self.env.step(a)

    def render(self, *args, **kwargs):
        return self.env.render(*args, **kwargs)

    @property
    def vehicle(self):
        return self.env.vehicle

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
