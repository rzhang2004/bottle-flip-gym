import math
from dataclasses import replace

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import bottle_flip_gym  # noqa: F401
from bottle_flip_gym.bottle import Bottle
from bottle_flip_gym.envs.launch import THROW_HIGH, THROW_LOW, decode_throw
from bottle_flip_gym.simulator import Throw, simulate
from bottle_flip_gym.task import is_success


@pytest.mark.parametrize("water", ["slices", "ice"])
@pytest.mark.filterwarnings("error::UserWarning")
def test_gymnasium_checker(water):
    check_env(gym.make("BottleLaunch-v0", water=water).unwrapped, skip_render_check=True)


def test_action_range_and_clipping():
    def fields(throw):
        return list(vars(throw).values())

    np.testing.assert_allclose(fields(decode_throw(-np.ones(5))), THROW_LOW)
    np.testing.assert_allclose(fields(decode_throw(np.ones(5) * 9)), THROW_HIGH)


def test_bottle_never_starts_inside_the_table():
    tilts = np.linspace(THROW_LOW[3], THROW_HIGH[3], 100)
    assert min(Bottle().lowest_point(THROW_LOW[4], t) for t in tilts) > 0.05


def test_seed_controls_noise():
    env = gym.make("BottleLaunch-v0", noise=1.0)
    env.action_space.seed(0)
    action = env.action_space.sample()

    def thrown(seed):
        env.reset(seed=seed)
        return env.step(action)[4]["throw"]

    assert thrown(1) == thrown(1)
    assert thrown(1) != thrown(2)


def test_contact_varies_only_when_asked():
    action = {"fill": 5, "throw": np.zeros(5, dtype=np.float32)}
    for vary in (True, False):
        env = gym.make("BottleLaunch-v0", vary_contact=vary)
        env.reset(seed=0)
        seen = set()
        for _ in range(12):
            info = env.step(action)[4]
            seen.add((info["restitution"], info["friction"]))
            env.reset()
        assert (len(seen) > 1) == vary


def test_zero_noise_executes_the_chosen_throw():
    env = gym.make("BottleLaunch-v0", noise=0.0)
    env.reset(seed=0)
    action = {"fill": 5, "throw": np.zeros(5, dtype=np.float32)}
    info = env.step(action)[4]
    assert info["throw"] == decode_throw(np.zeros(5))
    assert info["fill"] == pytest.approx(0.30)


def test_success_rules():
    standing = simulate(Bottle(), "ice", 0.3, Throw(0, 0, 0, 0, Bottle().height / 2))
    assert not is_success(standing)  # never flipped
    flipped = replace(standing, rotation=2 * math.pi, max_clearance=0.3)
    assert is_success(flipped)
    assert not is_success(replace(flipped, rotation=4 * math.pi))  # double flip
    assert not is_success(replace(flipped, rotation=-2 * math.pi))  # wrong way
    assert not is_success(replace(flipped, rotation=math.pi))  # landed on its cap
    assert not is_success(replace(flipped, max_clearance=0.05))  # rolled, not thrown
    assert not is_success(replace(flipped, at_rest=False))
