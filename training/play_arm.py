"""Play flips with a copy of the arm's policy.

Needs only NumPy and the gym, not PyTorch, so that worker processes and cloud machines stay small.
"""

import json

import numpy as np

from bottle_flip_gym.envs.arm import BottleFlipArmEnv
from bottle_flip_gym.envs.launch import FILLS


def act(layers, observation):
    for weight, bias in layers[:-1]:
        observation = np.tanh(weight @ observation + bias)
    return layers[-1][0] @ observation + layers[-1][1]


_environments: dict = {}


def play(task):
    """Play episodes. Returns observations, actions, rewards and lengths, plus successes.

    The task may end with the chance of choosing each of FILLS. The last result is then the index
    of the fill drawn for each episode; otherwise it is all -1.
    """
    settings, actor, episodes, seed, explore, *chances = task
    key = json.dumps(settings)
    if key not in _environments:
        _environments[key] = BottleFlipArmEnv(**settings)
    env = _environments[key]
    layers, spread = actor
    rng = np.random.default_rng(seed)
    observations, actions, rewards, lengths, successes, fills = [], [], [], [], [], []
    for _ in range(episodes):
        fill, options = -1, None
        if chances:
            fill = int(rng.choice(len(FILLS), p=chances[0]))
            options = {"fill": float(FILLS[fill])}
        fills.append(fill)
        observation, _ = env.reset(seed=int(rng.integers(2**31)), options=options)
        done, length = False, 0
        while not done:
            action = act(layers, observation)
            if explore:
                action = action + spread * rng.standard_normal(len(action))
            observations.append(observation)
            actions.append(action)
            observation, reward, done, _, info = env.step(action)
            rewards.append(reward)
            length += 1
        lengths.append(length)
        successes.append(info["is_success"])
    return (
        np.array(observations, dtype=np.float32), np.array(actions, dtype=np.float32),
        np.array(rewards, dtype=np.float32), lengths, successes, fills,
    )  # fmt: skip
