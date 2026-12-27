"""A planar robot arm that swings a bottle held by the neck, then lets go.

Three joints (shoulder, elbow, wrist) turn in the plane of the flip. With all joints at zero the
arm hangs straight down and the bottle is upright, held by its neck. The bottle's rotation is
therefore the sum of the joint angles.

While held, the bottle is fixed to the hand and its water is free to move. At release its state,
moving water included, is handed to `simulate`. The hand is assumed to get out of the way: the
arm cannot touch the bottle after letting go. Arm sizes and strengths are assumptions.
"""

import math
from dataclasses import dataclass, field
from functools import lru_cache

import mujoco
import numpy as np

from .bottle import Bottle
from .particles import ParticleWater
from .simulator import TIMESTEP, bottle_xml, build_model, scene_xml

UPPER_ARM, FOREARM, HAND = 0.30, 0.25, 0.06  # m; the hand reaches from the wrist to the neck
GRIP_BELOW_TOP = 0.02  # m
SHOULDER_HEIGHT = 0.70  # m above the table
CONTROL_STEPS = 20  # simulator steps per decision, so 50 decisions per second
MAX_JOINT_SPEED = np.array([8.0, 12.0, 25.0])  # rad/s, how fast the targets may move
JOINT_LOW = np.array([-2.5, -2.6, -2.2])
JOINT_HIGH = np.array([2.5, 2.6, 2.2])
MAX_TORQUE = (60, 30, 6)  # N m
STIFFNESS = (1000, 400, 60)  # N m per rad
DAMPING = (28, 10, 1.2)  # N m s per rad


def _arm_xml(inner: str) -> str:
    """Nested arm bodies, with `inner` attached to the hand."""
    look = 'type="capsule" class="visual" rgba="0.35 0.38 0.45 1"'
    joint = 'type="hinge" axis="0 -1 0" armature="0.004"'
    # The arm sits beside the bottle's plane (y > 0) so that it does not hide the bottle.
    return f"""
    <geom class="visual" type="cylinder" fromto="0 0.09 0 0 0.09 {SHOULDER_HEIGHT}" size="0.025"
          rgba="0.6 0.62 0.68 1"/>
    <body name="upper_arm" pos="0 0 {SHOULDER_HEIGHT}" gravcomp="1">
      <joint name="shoulder" {joint}/>
      <geom {look} fromto="0 0.05 0 0 0.05 {-UPPER_ARM}" size="0.022" mass="1.0"/>
      <body name="forearm" pos="0 0 {-UPPER_ARM}" gravcomp="1">
        <joint name="elbow" {joint}/>
        <geom {look} fromto="0 0.05 0 0 0.05 {-FOREARM}" size="0.018" mass="0.6"/>
        <body name="hand" pos="0 0 {-FOREARM}" gravcomp="1">
          <joint name="wrist" {joint}/>
          <geom {look} fromto="0 0.05 0 0 0.02 {-HAND}" size="0.012" mass="0.15"/>
          {inner}
        </body>
      </body>
    </body>"""


@lru_cache(maxsize=128)
def build_arm_model(bottle: Bottle, water: str, fill: float) -> mujoco.MjModel:
    build_model(bottle, water, fill)  # validates the settings
    middle = -HAND - (bottle.height / 2 - GRIP_BELOW_TOP)
    held = bottle_xml(bottle, water, fill, pos=f"0 0 {middle}", collides=False)
    motors = "".join(
        f'<position joint="{name}" kp="{kp}" kv="{kv}" forcerange="{-torque} {torque}"/>'
        for name, kp, kv, torque in zip(
            ("shoulder", "elbow", "wrist"), STIFFNESS, DAMPING, MAX_TORQUE
        )
    )
    return mujoco.MjModel.from_xml_string(
        scene_xml(
            _arm_xml(held),
            integrator="Euler" if water == "particles" else "RK4",
            extra=f"<actuator>{motors}</actuator>",
        )
    )


@lru_cache(maxsize=32)
def build_display_model(bottle: Bottle, water: str, fill: float) -> mujoco.MjModel:
    """The free bottle first, then the empty arm, for drawing both parts of a flip."""
    joints = """
      <joint name="x" type="slide" axis="1 0 0"/>
      <joint name="z" type="slide" axis="0 0 1"/>
      <joint name="rotation" type="hinge" axis="0 -1 0"/>"""
    return mujoco.MjModel.from_xml_string(
        scene_xml(bottle_xml(bottle, water, fill, joints) + _arm_xml(""))
    )


def start_pose(bottle: Bottle) -> np.ndarray:
    """Joint angles that stand the bottle on the table, directly below the shoulder."""
    drop = SHOULDER_HEIGHT - (bottle.height - GRIP_BELOW_TOP + HAND)
    cosine = (UPPER_ARM**2 + drop**2 - FOREARM**2) / (2 * UPPER_ARM * drop)
    shoulder = -math.acos(cosine)  # elbow behind, like a person's
    elbow_x, elbow_z = UPPER_ARM * math.sin(shoulder), -UPPER_ARM * math.cos(shoulder)
    forearm = math.atan2(-elbow_x, drop + elbow_z)
    return np.array([shoulder, forearm - shoulder, -forearm])


@dataclass
class Swing:
    """The arm holding a bottle. Call `advance` until it is time to let go."""

    bottle: Bottle
    water: str
    fill: float
    record_every: int = 0
    spacing: float = 0.005  # m, for particle water only
    times: list = field(default_factory=list)
    states: list = field(default_factory=list)  # (bottle and water positions, joint angles)
    particles: list = field(default_factory=list)  # positions, for particle water only

    def __post_init__(self):
        self.model = build_arm_model(self.bottle, self.water, self.fill)
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:3] = self.target = start_pose(self.bottle)
        self.data.ctrl[:] = self.target
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        self.body = self.model.body("bottle").id
        self.hit_table = False
        self.fluid = None
        if self.water == "particles":
            self.fluid = ParticleWater(self.bottle, self.fill, self.spacing)
            self.fluid.place(self.data.xpos[self.body].copy(), np.eye(3), np.zeros(3), np.zeros(3))

    @property
    def joints(self):
        return self.data.qpos[:3], self.data.qvel[:3]

    def advance(self, speed: np.ndarray, steps: int = CONTROL_STEPS) -> None:
        """Move the joint targets at `speed` (fractions of the maximum) for some steps."""
        rate = np.clip(speed, -1, 1) * MAX_JOINT_SPEED * TIMESTEP
        for _ in range(steps):
            if self.record_every and self.steps % self.record_every == 0:
                self.times.append(self.data.time)
                self.states.append((self.bottle_state()[0], self.data.qpos[:3].copy()))
                if self.fluid:
                    self.particles.append(self.fluid.x.copy())
            self.target = np.clip(self.target + rate, JOINT_LOW, JOINT_HIGH)
            self.data.ctrl[:] = self.target
            if self.fluid:
                self._step_with_particles()
            else:
                mujoco.mj_step(self.model, self.data)
            self.steps += 1
            _, z, tilt = self.bottle_pose()
            wrist_height = self.data.xpos[self.body - 1, 2]
            if self.bottle.lowest_point(z, tilt) < -0.005 or wrist_height < 0:
                self.hit_table = True
                return

    def _step_with_particles(self) -> None:
        """Advance the arm and the water together by one TIMESTEP, in the water's small steps."""
        model, data, fluid = self.model, self.data, self.fluid
        model.opt.timestep = fluid.dt
        velocity = np.zeros(6)
        for _ in range(fluid.steps_per_ms):
            mujoco.mj_step1(model, data)
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, self.body, velocity, 0)
            axis = data.xmat[self.body].reshape(3, 3)[:, 2]
            force, torque = fluid.forces(
                data.xpos[self.body].copy(), axis.copy(), velocity[3:], velocity[:3]
            )
            data.xfrc_applied[self.body] = [*force, *torque]
            mujoco.mj_step2(model, data)
            fluid.advance()
        # Leave the positions up to date, as the callers expect.
        mujoco.mj_kinematics(model, data)

    def center_of_mass(self) -> np.ndarray:
        """Where the bottle and its water balance, relative to the bottle's middle."""
        middle = self.data.xpos[self.body]
        if not self.fluid:
            return self.data.subtree_com[self.body] - middle
        water = self.fluid.mass * (self.fluid.x - middle).sum(0)
        return water / (self.bottle.mass + self.fluid.mass * len(self.fluid.x))

    def bottle_pose(self) -> tuple[float, float, float]:
        x, _, z = self.data.xpos[self.body]
        return float(x), float(z), float(self.data.qpos[:3].sum())

    def bottle_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Positions and velocities in the layout of the free-flight model."""
        mujoco.mj_forward(self.model, self.data)
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY, self.body, velocity, 0
        )
        qpos = np.concatenate([self.bottle_pose(), self.data.qpos[3:]])
        qvel = np.concatenate([[velocity[3], velocity[5], -velocity[1]], self.data.qvel[3:]])
        return qpos, qvel
