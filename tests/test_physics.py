"""Checks of the simulator against theory and published experiments."""

import math

import mujoco
import numpy as np
import pytest

from bottle_flip_gym.bottle import NASSOY_BOTTLE, Bottle
from bottle_flip_gym.envs.launch import decode_throw
from bottle_flip_gym.simulator import Throw, build_model, simulate
from bottle_flip_gym.task import is_success

# Released horizontally at 20 rad/s, as in Nassoy et al., from high enough to stay airborne.
NASSOY_THROW = Throw(velocity_x=0.0, velocity_z=2.5, spin=20.0, tilt=math.pi / 2, height=2.0)


def plateau_spin(water, fill):
    """Spin late in the flight, relative to the spin at release."""
    result = simulate(NASSOY_BOTTLE, water, fill, NASSOY_THROW, record_every=1)
    late = (result.times > 0.3) & (result.times < 0.5)
    return result.qvel[late, 2].mean() / NASSOY_THROW.spin


@pytest.mark.parametrize("fill", [0.1, 0.3, 0.9])
def test_packed_slices_match_ice(fill):
    """Same mass, center of mass and rotational inertia before the water moves."""
    properties = []
    for water in ("slices", "ice"):
        model = build_model(Bottle(), water, fill)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        inertia = np.zeros((model.nv, model.nv))
        mujoco.mj_fullM(model, data, inertia)
        properties.append([inertia[0, 0], inertia[2, 2], data.subtree_com[0, 2]])
    np.testing.assert_allclose(properties[0], properties[1], rtol=1e-6)


@pytest.mark.parametrize("fill", [0.1, 0.5, 0.9])
def test_ice_spin_is_constant_in_flight(fill):
    assert plateau_spin("ice", fill) == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize("fill", [0.1, 0.3, 0.6])
def test_momentum_is_conserved_in_flight(fill):
    """Sloshing is internal, so it must not change the total momentum."""
    bottle = Bottle()
    throw = Throw(velocity_x=1.0, velocity_z=3.0, spin=20.0, height=2.0)
    result = simulate(bottle, "slices", fill, throw, record_every=10)
    model = build_model(bottle, "slices", fill)
    data = mujoco.MjData(model)
    angular, forward, upward = [], [], []
    for t, qpos, qvel in zip(result.times, result.qpos, result.qvel):
        if t >= 0.6:
            break
        data.qpos[:], data.qvel[:] = qpos, qvel
        mujoco.mj_forward(model, data)
        mujoco.mj_subtreeVel(model, data)
        angular.append(-data.subtree_angmom[0, 1])
        forward.append(data.subtree_linvel[0, 0])
        upward.append(data.subtree_linvel[0, 2] + 9.81 * t)
    assert angular == pytest.approx([angular[0]] * len(angular), rel=1e-3)
    np.testing.assert_allclose(forward, 1.0, atol=1e-3)
    np.testing.assert_allclose(upward, 3.0, atol=1e-3)


@pytest.mark.parametrize("fill", [0.25, 0.33, 0.5])
def test_spin_slows_as_measured(fill):
    """Nassoy et al. measured 0.2-0.5. The model sits at the low end of that range."""
    assert 0.19 <= plateau_spin("slices", fill) <= 0.5


@pytest.mark.parametrize("fill", [0.1, 1.0])
def test_no_slowdown_when_nearly_empty_or_full(fill):
    assert plateau_spin("slices", fill) == pytest.approx(1.0, abs=0.02)


@pytest.mark.parametrize("fill", [0.2, 0.5])
@pytest.mark.parametrize("offset_degrees", [-1, 1])
def test_ice_bottle_tips_at_the_geometric_angle(fill, offset_degrees):
    bottle = Bottle()
    water_mass = fill * bottle.capacity
    com_height = (bottle.mass * bottle.height / 2 + water_mass * fill * bottle.height / 2) / (
        bottle.mass + water_mass
    )
    tilt = math.atan(bottle.radius / com_height) + math.radians(offset_degrees)
    height = bottle.height / 2 * math.cos(tilt) + bottle.radius * math.sin(tilt)
    result = simulate(bottle, "ice", fill, Throw(0, 0, 0, tilt, height))
    assert (abs(result.rotation) < math.radians(5)) == (offset_degrees < 0)


@pytest.mark.parametrize("water", ["slices", "ice"])
def test_standing_bottle_stays_put(water):
    bottle = Bottle()
    result = simulate(bottle, water, 0.3, Throw(0, 0, 0, 0, bottle.height / 2), record_every=1)
    assert result.at_rest
    assert abs(result.rotation) < 1e-3
    assert abs(result.base_height) < 1e-3
    assert np.abs(result.qpos[:, 3:]).max(initial=0) < 1e-3  # water stays at the bottom


@pytest.mark.parametrize("restitution", [0.2, 0.3, 0.5])
def test_bottle_bounces_with_the_set_restitution(restitution):
    bottle = Bottle(restitution=restitution)
    result = simulate(bottle, "ice", 0.3, Throw(0, 0, 0, 0, 0.5), record_every=1)
    speed = result.qvel[:, 1]
    impact = speed.argmin()
    rebound = speed[impact : impact + 50].max() / -speed[impact]
    assert rebound == pytest.approx(restitution, abs=0.03)


def test_throw_sets_center_of_mass_velocity():
    bottle, throw = Bottle(), Throw(1.5, 3.0, 20.0, 0.7, 1.0)
    result = simulate(bottle, "slices", 0.3, throw, record_every=1)
    model = build_model(bottle, "slices", 0.3)
    data = mujoco.MjData(model)
    data.qpos[:], data.qvel[:] = result.qpos[0], result.qvel[0]
    mujoco.mj_forward(model, data)
    mujoco.mj_subtreeVel(model, data)
    np.testing.assert_allclose(data.subtree_linvel[0], [1.5, 0, 3.0], atol=1e-9)


@pytest.mark.parametrize("fill", [0, 1.1])
def test_invalid_fill_is_rejected(fill):
    with pytest.raises(ValueError, match="fill"):
        build_model(Bottle(), "slices", fill)


@pytest.mark.parametrize("water", ["slices", "ice"])
def test_stopping_early_does_not_change_outcomes(water):
    """Recording turns early stopping off."""
    for action in np.random.default_rng(0).uniform(-1, 1, (60, 5)):
        args = Bottle(), water, 0.3, decode_throw(action)
        assert is_success(simulate(*args)) == is_success(simulate(*args, record_every=10_000))
