"""Headless wrapper around the unmodified PushT environment from stable-worldmodel 0.0.6.

The environment uses its default variation; it does not replay the original seeded episodes.
Import this before torch in a fresh process, because it loads its own pinned pymunk.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import types

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'source' / 'stable_worldmodel'
sys.path.insert(0, str(HERE / '.sim-deps'))
os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')

import numpy as np
import pymunk

if pymunk.version != '7.2.0':
    raise RuntimeError(f'Expected isolated Pymunk 7.2.0, got {pymunk.version}; use a fresh Python process')


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _namespace(name, path):
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    module.__gpu_lab_minimal_loader__ = True
    sys.modules[name] = module
    return module


def _load_original_push_t():
    if 'stable_worldmodel' in sys.modules:
        package = sys.modules['stable_worldmodel']
        if not getattr(package, '__gpu_lab_minimal_loader__', False):
            raise RuntimeError('A different stable_worldmodel package is already loaded; use a fresh process')
        return sys.modules['stable_worldmodel.envs.pusht.env'].PushT
    for relative, expected in json.loads((HERE / 'source_hashes.json').read_text()).items():
        actual = hashlib.sha256((HERE / 'source' / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f'Pinned simulator source hash mismatch: {relative}')
    package = _namespace('stable_worldmodel', SOURCE)
    package.utils = _module('stable_worldmodel.utils', SOURCE / 'utils.py')
    package.spaces = _module('stable_worldmodel.spaces', SOURCE / 'spaces.py')
    envs = _namespace('stable_worldmodel.envs', SOURCE / 'envs')
    package.envs = envs
    envs.utils = _module('stable_worldmodel.envs.utils', SOURCE / 'envs' / 'utils.py')
    envs.pusht = _namespace('stable_worldmodel.envs.pusht', SOURCE / 'envs' / 'pusht')
    return _module('stable_worldmodel.envs.pusht.env', SOURCE / 'envs' / 'pusht' / 'env.py').PushT


PushT = _load_original_push_t()


class PushTAdapter:
    """The original reset, step and render, plus input checks and RGB images in the observations."""
    def __init__(self):
        self.env = PushT(resolution=224, render_mode='rgb_array', relative=True,
                         with_target=True, render_action=False)
        self.goal_state = None
        self.seed = None

    @staticmethod
    def _state(value, name):
        state = np.asarray(value, dtype=np.float64).copy()
        if state.shape != (7,) or not np.isfinite(state).all():
            raise ValueError(f'{name} must be a finite seven-value state')
        if not 0 <= state[4] < 2 * np.pi:
            raise ValueError(f'{name} angle must be in [0,2*pi), as in source observations')
        return state

    def reset(self, state, goal, seed=42):
        state = self._state(state, 'state')
        goal = self._state(goal, 'goal')
        self.goal_state = goal.copy()
        self.seed = int(seed)
        observation, info = self.env.reset(seed=self.seed, options={
            'state': state, 'goal_state': goal, 'variation': []})
        observation = dict(observation)
        observation['pixels'] = self.render()
        return observation, info

    def step(self, action):
        if self.goal_state is None:
            raise RuntimeError('reset must be called before step')
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError('action must contain two finite raw source-action coordinates')
        observation, reward, terminated, truncated, info = self.env.step(action.copy())
        observation = dict(observation)
        observation['pixels'] = self.render()
        return observation, float(reward), bool(terminated), bool(truncated), info

    def render(self):
        if self.goal_state is None:
            raise RuntimeError('reset must be called before render')
        image = self.env.render()
        if image.dtype != np.uint8 or image.shape != (224, 224, 3):
            raise RuntimeError('Unexpected source render shape or dtype')
        return image.copy()

    def evaluate(self, state=None):
        """(success, distance) from the original environment, over the full seven-coordinate state."""
        current = self.env._get_obs() if state is None else self._state(state, 'state')
        success, distance = self.env.eval_state(self.goal_state, current)
        return bool(success), float(distance)

    def close(self):
        self.env.close()


def create_simulator():
    return PushTAdapter()
