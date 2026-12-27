"""Checks of the robot arm and its hand-off to the flight simulator."""

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import bottle_flip_gym  # noqa: F401  (registers the environments)
from bottle_flip_gym.arm import Swing
from bottle_flip_gym.bottle import Bottle
from bottle_flip_gym.envs.arm import BottleFlipArmEnv
from bottle_flip_gym.particles import ParticleWater
from bottle_flip_gym.simulator import build_model, simulate

SWING = np.array([0.6, 0.7, 0.9])


def test_gymnasium_checker():
    check_env(gym.make("BottleFlipArm-v0").unwrapped, skip_render_check=True)


@pytest.mark.parametrize("fill", [0.1, 0.5, 0.9])
def test_arm_starts_with_the_bottle_standing_and_holds_it_still(fill):
    swing = Swing(Bottle(), "slices", fill)
    x, z, tilt = swing.bottle_pose()
    assert (x, tilt) == pytest.approx((0, 0), abs=1e-9)
    assert Bottle().lowest_point(z, tilt) == pytest.approx(0, abs=1e-9)
    swing.advance(np.zeros(3), 500)
    assert not swing.hit_table
    assert swing.bottle_pose() == pytest.approx((x, z, tilt), abs=0.005)


def test_release_hands_over_position_and_velocity():
    bottle = Bottle()
    swing = Swing(bottle, "slices", 0.3)
    swing.advance(SWING, 150)
    before = np.array(swing.bottle_pose())
    swing.advance(SWING, 1)
    qpos, qvel = swing.bottle_state()
    middle = qvel[:3].copy()
    swing.advance(SWING, 1)
    after = np.array(swing.bottle_pose())
    np.testing.assert_allclose(middle, (after - before) / 0.002, rtol=0.02, atol=0.02)
    assert abs(middle[2]) > 1  # it really was swinging

    result = simulate(bottle, "slices", 0.3, None, record_every=1, start=(qpos, qvel))
    np.testing.assert_allclose(result.qpos[0], qpos)
    assert len(qpos) == build_model(bottle, "slices", 0.3).nq


def test_letting_go_late_fails():
    env = BottleFlipArmEnv(noise=0)
    env.reset(seed=0)
    done = False
    while not done:
        _, reward, done, _, info = env.step([0.4, 0.4, 1.0, -1.0])
    assert reward == 0
    assert "release" not in info


def test_larger_release_values_let_go_earlier():
    times = []
    for value in (1.0, 0.5, 0.1):
        env = BottleFlipArmEnv(noise=0)
        env.reset(seed=0)
        for _ in range(3):
            env.step([*SWING, -1.0])
        times.append(env.step([*SWING, value])[4]["swing_time"])
    np.testing.assert_allclose(np.subtract(times, times[0]), [0, 0.010, 0.018], atol=1e-9)


def test_seed_controls_noise():
    def tilt(seed):
        env = BottleFlipArmEnv()
        env.reset(seed=seed)
        for _ in range(3):
            env.step([*SWING, -1.0])
        return env.step([*SWING, 1.0])[4]["release"]["tilt"]

    assert tilt(1) == tilt(1) != tilt(2)


def test_particle_water_rests_on_the_held_bottle():
    bottle = Bottle()
    swing = Swing(bottle, "particles", 0.3, spacing=0.007)
    x, z, tilt = swing.bottle_pose()
    pushes = []
    for _ in range(200):
        swing.advance(np.zeros(3), 1)
        pushes.append(swing.data.xfrc_applied[swing.body, 2])
    assert np.mean(pushes[50:]) == pytest.approx(-0.3 * bottle.capacity * 9.81, rel=0.05)
    assert swing.bottle_pose() == pytest.approx((x, z, tilt), abs=0.005)


def test_particle_water_stays_in_the_swinging_bottle_and_flies_on():
    bottle = Bottle()
    swing = Swing(bottle, "particles", 0.3, spacing=0.007)
    swing.advance(SWING, 150)
    before = np.array(swing.bottle_pose())
    swing.advance(SWING, 1)
    qpos, qvel = swing.bottle_state()
    middle = qvel[:3].copy()
    fluid = swing.fluid
    tilt = qpos[2]
    along = (fluid.x - [qpos[0], 0, qpos[1]]) @ [-np.sin(tilt), 0, np.cos(tilt)]
    across = (fluid.x - [qpos[0], 0, qpos[1]]) @ [np.cos(tilt), 0, np.sin(tilt)]
    assert np.abs(along).max() < bottle.height / 2 + 0.001
    assert np.hypot(across, fluid.x[:, 1]).max() < bottle.radius + 0.001

    momentum = bottle.mass * qvel[0] + fluid.mass * fluid.v[:, 0].sum()
    result = simulate(
        bottle, "particles", 0.3, None, record_every=1, start=(qpos, qvel), fluid=fluid
    )
    np.testing.assert_allclose(result.qpos[0, :3], qpos[:3])
    flying = result.times < result.landing_time - 0.002
    total = bottle.mass * result.qvel[:, 0] + fluid.mass * result.particles[:, :, 3].sum(1)
    np.testing.assert_allclose(total[flying], momentum, rtol=1e-6)

    swing = Swing(bottle, "particles", 0.3, spacing=0.007)
    swing.advance(SWING, 152)
    after = np.array(swing.bottle_pose())
    np.testing.assert_allclose(middle, (after - before) / 0.002, rtol=0.02, atol=0.02)
    assert abs(middle[2]) > 1  # it really was swinging


def test_carrying_water_moves_it_rigidly():
    def placed(x, z, tilt, vx, vz, spin):
        fluid = ParticleWater(Bottle(), 0.3, 0.007)
        c, s = np.cos(tilt), np.sin(tilt)
        rotation = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
        fluid.place(np.array([x, 0, z]), rotation, np.array([vx, 0, vz]), np.array([0, -spin, 0]))
        return fluid

    old, new = (0.1, 0.5, 0.4, 1.0, 2.0, 12.0), (0.12, 0.45, 0.6, 0.8, 2.3, 9.0)
    moved, expected = placed(*old), placed(*new)
    moved.carry(old, new)
    np.testing.assert_allclose(moved.x, expected.x, atol=1e-12)
    np.testing.assert_allclose(moved.v, expected.v, atol=1e-12)


def test_center_of_mass_matches_ice():
    swings = [Swing(Bottle(), water, 0.4, spacing=0.005) for water in ("ice", "particles")]
    ice, particles = (swing.center_of_mass() for swing in swings)
    np.testing.assert_allclose(particles, ice, atol=0.003)
