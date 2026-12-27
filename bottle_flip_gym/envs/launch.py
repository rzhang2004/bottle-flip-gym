"""BottleLaunch-v0: choose a fill and a throw, with no robot arm.

Each episode is one decision. `step` simulates the whole flight and landing, then ends the
episode. The reward is 1 for a successful flip and 0 otherwise, with no shaping, so
nothing hints at which fill is best.
"""

import dataclasses
import math
from typing import ClassVar

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from ..bottle import Bottle
from ..simulator import TIMESTEP, FlipResult, Throw, build_model, simulate
from ..task import add_noise, is_success, vary_contact

FILLS = np.arange(1, 20) * 0.05  # 5%, 10%, ... 95%

MAX_NOISE = 10.0

# Range of each throw parameter, in the order of the fields of Throw.
THROW_LOW = np.array([0.0, 0.0, 5.0, math.radians(-45), 0.20])
THROW_HIGH = np.array([2.0, 5.0, 40.0, math.radians(90), 0.80])


def decode_throw(action: np.ndarray) -> Throw:
    """Map an action in [-1, 1]^5 to a throw. Values outside are clipped."""
    unit = (np.clip(np.asarray(action, dtype=np.float64), -1, 1) + 1) / 2
    return Throw(*(THROW_LOW + unit * (THROW_HIGH - THROW_LOW)).tolist())


def encode_throw(throw: Throw) -> np.ndarray:
    """The action that produces a throw: the inverse of decode_throw."""
    unit = (np.array(dataclasses.astuple(throw)) - THROW_LOW) / (THROW_HIGH - THROW_LOW)
    return (2 * unit - 1).astype(np.float32)


class BottleLaunchEnv(gym.Env):
    """
    Action: `fill`, an index into FILLS, and `throw`, five values in [-1, 1] for forward
    velocity, upward velocity, spin, tilt at release, and release height.

    Observation: the noise level, the only thing that varies between setups.

    Args:
        water: "slices" for fast liquid, "particles" for slow but realistic liquid, or "ice" for
            the frozen control.
        noise: throwing error, in multiples of the standard deviations in task.py.
        bottle: bottle geometry and contact parameters.
        vary_contact: draw a new bounce and friction for each throw, instead of the bottle's.
        render_mode: "rgb_array_list" makes `render` return the frames of the last flip.
    """

    metadata: ClassVar[dict] = {"render_modes": ["rgb_array_list"], "render_fps": 50}

    def __init__(
        self,
        water: str = "slices",
        noise: float = 1.0,
        bottle: Bottle | None = None,
        vary_contact: bool = True,
        render_mode: str | None = None,
    ):
        if not 0 <= noise <= MAX_NOISE:
            raise ValueError(f"noise must be between 0 and {MAX_NOISE}")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"unsupported render_mode {render_mode!r}")
        self.water = water
        self.noise = noise
        self.bottle = bottle or Bottle()
        self.vary_contact = vary_contact
        self.render_mode = render_mode
        build_model(self.bottle, water, 0.5)  # fail now if the settings are invalid

        self.action_space = spaces.Dict(
            {
                "fill": spaces.Discrete(len(FILLS)),
                "throw": spaces.Box(-1.0, 1.0, shape=(5,), dtype=np.float32),
            }
        )
        self.observation_space = spaces.Box(0.0, MAX_NOISE, shape=(1,), dtype=np.float32)
        self._last_flip: tuple[float, FlipResult] | None = None

    def _observation(self) -> np.ndarray:
        return np.array([self.noise], dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._last_flip = None
        return self._observation(), {}

    def step(self, action):
        fill = float(FILLS[action["fill"]])
        throw = add_noise(decode_throw(action["throw"]), self.noise, self.np_random)
        steps_per_frame = round(1 / (self.metadata["render_fps"] * TIMESTEP))
        bottle = vary_contact(self.bottle, self.np_random) if self.vary_contact else self.bottle
        result = simulate(
            bottle,
            self.water,
            fill,
            throw,
            record_every=steps_per_frame if self.render_mode else 0,
        )
        self._last_flip = fill, result
        success = is_success(result)
        info = {
            "is_success": success,
            "fill": fill,
            "throw": throw,
            "restitution": bottle.restitution,
            "friction": bottle.friction,
            "rotation": result.rotation,
            "max_clearance": result.max_clearance,
            "landing_time": result.landing_time,
            "landing_tilt": result.landing_tilt,
            "landing_spin": result.landing_spin,
        }
        return self._observation(), float(success), True, False, info

    def render(self):
        if self.render_mode is None or self._last_flip is None:
            return []
        fill, result = self._last_flip
        return render_flip(self.bottle, self.water, fill, result)


def flip_camera(model, x, z, bottle_height, width, height) -> mujoco.MjvCamera:
    """A side view that fits all the given positions."""
    margin = 0.75 * bottle_height
    x_min, x_max, z_max = min(x) - margin, max(x) + margin, max(z) + margin
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation = 90, -5
    camera.lookat[:] = (x_min + x_max) / 2, 0, z_max / 2
    half_view = math.tan(math.radians(model.vis.global_.fovy) / 2)
    camera.distance = 1.1 * max(z_max / 2, (x_max - x_min) / 2 * height / width) / half_view
    return camera


def _draw_particles(scene: mujoco.MjvScene, positions: np.ndarray) -> None:
    """Add one small blue ball per particle to a scene."""
    size, color = np.full(3, 0.0025), np.array([0.2, 0.5, 0.9, 1.0], dtype=np.float32)
    for position in positions[: scene.maxgeom - scene.ngeom]:
        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom],
            mujoco.mjtGeom.mjGEOM_SPHERE,
            size,
            position,
            np.eye(3).ravel(),
            color,
        )
        scene.ngeom += 1


def render_flip(
    bottle: Bottle, water: str, fill: float, result: FlipResult, width: int = 640, height: int = 480
) -> list[np.ndarray]:
    """Draw the recorded states of a flip, one frame each, framing the whole path."""
    model = build_model(bottle, water, fill)
    data = mujoco.MjData(model)
    camera = flip_camera(model, result.qpos[:, 0], result.qpos[:, 1], bottle.height, width, height)

    frames = []
    with mujoco.Renderer(model, height, width) as renderer:
        for i, qpos in enumerate(result.qpos):
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera)
            if result.particles is not None:
                _draw_particles(renderer.scene, result.particles[i, :, :3])
            frames.append(renderer.render())
    return frames
