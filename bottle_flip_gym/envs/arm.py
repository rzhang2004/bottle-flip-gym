"""BottleFlipArm-v0: a robot arm swings the bottle and lets go.

Each step is 20 ms of arm movement. When the arm lets go, the whole flight and landing are
simulated at once and the episode ends. The reward is 1 for a successful flip and 0 otherwise,
judged by the same rules as BottleLaunch-v0. The arm must let go before the bottle has turned
90 degrees; otherwise the attempt fails. `shaped=True` adds hints for learning to throw.
"""

import math
from typing import ClassVar

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from ..arm import (
    CONTROL_STEPS,
    JOINT_HIGH,
    MAX_JOINT_SPEED,
    Swing,
    build_arm_model,
    build_display_model,
)
from ..bottle import Bottle
from ..simulator import TIMESTEP, simulate
from ..task import (
    FULL_TURN,
    HEIGHT_NOISE,
    SPIN_NOISE,
    TILT_NOISE,
    VELOCITY_NOISE,
    is_success,
    vary_contact,
)
from .launch import FILLS, MAX_NOISE, _draw_particles, flip_camera

MAX_SWING_STEPS = 50  # 1 s
# The limit in BottleLaunch-v0. Without it, the arm carries the bottle most of the way around and
# drops it, which is not a flip.
MAX_RELEASE_TILT = math.radians(90)


class BottleFlipArmEnv(gym.Env):
    """
    Action: four values in [-1, 1]. The first three are speeds for the shoulder, elbow and wrist
    targets, as fractions of each joint's maximum. The fourth lets go when positive; larger
    values let go earlier within the 20 ms step (1 = at its start, near 0 = at its end).

    Observation: joint targets, angles and speeds, bottle position, tilt and velocity, fill, and
    time. The water's motion is not included, because a real robot could not see it.

    Args:
        fill: fraction of capacity, or None to draw one of FILLS for each episode. Either way,
            `reset(options={"fill": 0.4})` overrides it for one episode.
        water: "slices" for fast liquid, "particles" for slow but realistic liquid, or "ice" for
            the frozen control.
        noise: error added at release, in the same units as BottleLaunch-v0.
        shaped: add learning hints to the reward. Never use this for measuring results.
        vary_contact: draw a new bounce and friction for each throw, instead of the bottle's.
        spacing: distance between particles in m, for particle water only.
    """

    metadata: ClassVar[dict] = {"render_modes": ["rgb_array_list"], "render_fps": 50}

    def __init__(
        self,
        fill: float | None = 0.3,
        water: str = "slices",
        noise: float = 1.0,
        shaped: bool = False,
        bottle: Bottle | None = None,
        vary_contact: bool = True,
        render_mode: str | None = None,
        spacing: float = 0.005,
    ):
        if not 0 <= noise <= MAX_NOISE:
            raise ValueError(f"noise must be between 0 and {MAX_NOISE}")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"unsupported render_mode {render_mode!r}")
        self.fill, self.water, self.noise, self.shaped = fill, water, noise, shaped
        self.bottle = bottle or Bottle()
        self.vary_contact, self.spacing = vary_contact, spacing
        self.render_mode = render_mode
        build_arm_model(self.bottle, water, 0.5 if fill is None else fill)  # check the settings
        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(17,), dtype=np.float32)

    def _observation(self) -> np.ndarray:
        angles, speeds = self.swing.joints
        positions, velocities = self.swing.bottle_state()
        return np.concatenate(
            [
                self.swing.target / JOINT_HIGH,
                angles / JOINT_HIGH,
                speeds / MAX_JOINT_SPEED,
                positions[:3],
                velocities[:3] / [3, 3, 20],
                [2 * self.swing.fill - 1, self.step_count / MAX_SWING_STEPS],
            ]
        ).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        fill = (options or {}).get("fill", self.fill)
        fill = float(self.np_random.choice(FILLS)) if fill is None else fill
        record = round(1 / (self.metadata["render_fps"] * TIMESTEP)) if self.render_mode else 0
        self.swing = Swing(self.bottle, self.water, fill, record, self.spacing)
        self.step_count, self.flight = 0, None
        return self._observation(), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
        letting_go = action[3] > 0
        steps = round((1 - action[3]) * CONTROL_STEPS) if letting_go else CONTROL_STEPS
        self.swing.advance(action[:3], steps)
        self.step_count += 1

        reward, info = 0.0, {"is_success": False, "fill": self.swing.fill}
        in_time = self.swing.bottle_pose()[2] <= MAX_RELEASE_TILT
        if letting_go and in_time and not self.swing.hit_table:
            result = self._fly()
            success = is_success(result)
            reward = float(success) + (
                shaping(result, self.release["velocity_x"]) if self.shaped else 0.0
            )
            info |= {
                "is_success": success,
                "rotation": result.rotation,
                "landing_tilt": result.landing_tilt,
                "landing_spin": result.landing_spin,
                "max_clearance": result.max_clearance,
                "release": self.release,
                "swing_time": self.swing.data.time,
            }
        done = (
            letting_go or not in_time or self.swing.hit_table or self.step_count >= MAX_SWING_STEPS
        )
        return self._observation(), reward, done, False, info

    def _fly(self):
        qpos, qvel = self.swing.bottle_state()
        before = np.concatenate([qpos[:3], qvel[:3]])
        error = self.noise * self.np_random.standard_normal(5)
        spin_error = SPIN_NOISE * error[2]
        # Change the spin about the center of mass, so it does not also change the velocity there.
        offset = self.swing.center_of_mass()
        qvel[0] += VELOCITY_NOISE * error[0] + spin_error * offset[2]
        qvel[1] += VELOCITY_NOISE * error[1] - spin_error * offset[0]
        qvel[2] += spin_error
        qpos[1] += HEIGHT_NOISE * error[4]
        qpos[2] += TILT_NOISE * error[3]
        self.release = {
            "velocity_x": float(qvel[0] - qvel[2] * offset[2]),
            "velocity_z": float(qvel[1] + qvel[2] * offset[0]),
            "spin": float(qvel[2]),
            "tilt": float(qpos[2]),
            "height": float(qpos[1]),
        }
        if self.swing.fluid:
            self.swing.fluid.carry(before, np.concatenate([qpos[:3], qvel[:3]]))
        bottle = vary_contact(self.bottle, self.np_random) if self.vary_contact else self.bottle
        self.flight = simulate(
            bottle,
            self.water,
            self.swing.fill,
            None,
            record_every=self.swing.record_every,
            start=(qpos, qvel),
            fluid=self.swing.fluid,
        )
        return self.flight

    def render(self):
        if self.render_mode is None or not self.swing.states:
            return []
        states, particles = list(self.swing.states), list(self.swing.particles)
        if self.flight is not None:
            hand = self.swing.data.qpos[:3].copy()  # drawn where it let go
            states += [(qpos, hand) for qpos in self.flight.qpos]
            if self.flight.particles is not None:
                particles += list(self.flight.particles[:, :, :3])
        model = build_display_model(self.bottle, self.water, self.swing.fill)
        data = mujoco.MjData(model)
        bottles = np.array([bottle[:2] for bottle, _ in states])
        frames = []
        with mujoco.Renderer(model, 480, 640) as renderer:
            camera = flip_camera(
                model, [*bottles[:, 0], -0.3], [*bottles[:, 1], 0.75], self.bottle.height, 640, 480
            )
            for i, (bottle, joints) in enumerate(states):
                data.qpos[:] = np.concatenate([bottle, joints])
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera)
                if particles:
                    _draw_particles(renderer.scene, particles[i])
                frames.append(renderer.render())
        return frames


def shaping(result, velocity_x: float) -> float:
    """Up to 0.5 for coming close: a full turn, landing upright, slowly, and without drifting.

    `velocity_x` is the forward speed of the center of mass, which stays constant in flight.
    Bottles that land upright but are still moving forward fall over.
    """
    if math.isnan(result.landing_tilt):
        return 0.0
    turned = min(max(result.landing_tilt, 0) / FULL_TURN, 1)
    miss = result.landing_tilt - FULL_TURN
    upright = math.exp(-((miss / 0.5) ** 2))
    slow = math.exp(-((result.landing_spin / 8) ** 2))
    steady = 1 / (1 + velocity_x**2)
    return 0.1 * turned + 0.1 * upright + 0.1 * upright * slow + 0.2 * upright * steady
