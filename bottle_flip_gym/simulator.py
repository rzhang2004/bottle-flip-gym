"""Simulates one bottle throw, from release until the bottle comes to rest.

Motion is planar: the bottle moves in x and z and rotates in that plane. Angles are
measured from upright, positive in the flip direction (base swings forward, toward +x).
"""

import math
from dataclasses import dataclass, field
from functools import lru_cache

import mujoco
import numpy as np

from .bottle import Bottle
from .particles import ParticleWater
from .table import TableContact
from .water import WATER_MODELS, contact_solref

TIMESTEP = 0.001  # s, with RK4; first-order integrators drift about 1% in momentum
MAX_TIME = 3.0  # s
STILL_TIME = 0.5  # s the bottle must stay still to count as at rest
# How far the bottle may move meanwhile. Its speed would be a poor test: particle water never
# calms completely, and keeps shaking a standing bottle quickly but by very little.
STILL_DISTANCE = 0.002  # m
STILL_ANGLE = math.radians(0.5)
FALLEN_CHECK_STEPS = 20
IMPACT_CLEARANCE = 0.01  # m, and IMPACT_SPEED in m/s: when particle water counts as hitting
IMPACT_SPEED = 0.5
IMPACT_TIME = 0.05  # s to keep treating it so afterwards


@dataclass(frozen=True)
class Throw:
    """State of the bottle at the moment of release."""

    velocity_x: float  # m/s, center of mass, forward
    velocity_z: float  # m/s, center of mass, up
    spin: float  # rad/s
    tilt: float = 0.0  # rad, rotation already made before release
    height: float = 0.4  # m, middle of the bottle above the table


@dataclass
class FlipResult:
    at_rest: bool
    rotation: float  # rad, total from upright
    base_height: float  # m, lowest point of the bottle at the end
    max_clearance: float  # m, highest the lowest point got before touching down
    duration: float  # s
    landing_time: float  # s, first touch (nan if none)
    landing_tilt: float  # rad, total rotation at first touch
    landing_spin: float  # rad/s, just before first touch
    times: np.ndarray = field(repr=False)
    qpos: np.ndarray = field(repr=False)
    qvel: np.ndarray = field(repr=False)
    particles: np.ndarray | None = field(default=None, repr=False)  # x, y, z and their velocities


@lru_cache(maxsize=128)
def build_model(bottle: Bottle, water: str, fill: float) -> mujoco.MjModel:
    if not 0 < fill <= 1:
        raise ValueError(f"fill must be in (0, 1], got {fill}")
    if water not in WATER_MODELS:
        raise ValueError(f"unknown water model {water!r}, choose from {sorted(WATER_MODELS)}")
    # Particle water steps are tiny, so the simplest integrator is accurate enough there, and it
    # comes with its own table contact (see table.py).
    particles = water == "particles"
    joints = """
      <joint name="x" type="slide" axis="1 0 0"/>
      <joint name="z" type="slide" axis="0 0 1"/>
      <joint name="rotation" type="hinge" axis="0 -1 0"/>"""
    return mujoco.MjModel.from_xml_string(
        scene_xml(
            bottle_xml(bottle, water, fill, joints, collides=not particles),
            integrator="Euler" if particles else "RK4",
        )
    )


def bottle_xml(
    bottle: Bottle, water: str, fill: float, joints: str = "", pos="0 0 0", collides=True
) -> str:
    """The bottle and its water as a MuJoCo body, centered on the middle of the bottle."""
    r, h, m = bottle.radius, bottle.height, bottle.mass
    transverse, axial = m * (r**2 / 2 + h**2 / 12), m * r**2
    # The shell has contact priority; otherwise MuJoCo averages its settings with the table's.
    return f"""
    <body name="bottle" pos="{pos}">
      {joints}
      <inertial pos="0 0 0" mass="{m}" diaginertia="{transverse} {transverse} {axial}"/>
      {WATER_MODELS[water](bottle, fill)}
      <geom name="shell" type="cylinder" size="{r} {h / 2}" rgba="0.6 0.8 0.95 0.3"
            priority="1" friction="{bottle.friction} 0.005 0.0001"
            contype="{int(collides)}" conaffinity="{int(collides)}"
            solref="{contact_solref(bottle.restitution)}"/>
      <geom class="visual" type="cylinder" size="{0.45 * r} 0.008"
            pos="0 0 {h / 2 + 0.008}" rgba="0.95 0.35 0.1 1"/>
    </body>"""


def scene_xml(bodies: str, integrator: str = "RK4", extra: str = "") -> str:
    """A MuJoCo scene with a table and the given bodies. `extra` goes after the bodies."""
    return f"""
    <mujoco>
      <compiler angle="radian"/>
      <option timestep="{TIMESTEP}" integrator="{integrator}" cone="elliptic"/>
      <visual>
        <global offwidth="960" offheight="720"/>
        <headlight ambient="0.45 0.45 0.45" diffuse="0.5 0.5 0.5"/>
        <map znear="0.01"/>
      </visual>
      <default>
        <default class="visual"><geom contype="0" conaffinity="0"/></default>
        <default class="water">
          <geom contype="0" conaffinity="0" rgba="0.15 0.45 0.9 1"/>
        </default>
      </default>
      <asset>
        <texture name="sky" type="skybox" builtin="flat" rgb1="0.93 0.94 0.96"
                 width="16" height="16"/>
        <texture name="grid" type="2d" builtin="checker" rgb1="0.80 0.82 0.85"
                 rgb2="0.72 0.74 0.78" width="256" height="256"/>
        <material name="table" texture="grid" texrepeat="10 10" texuniform="true"/>
      </asset>
      <worldbody>
        <light pos="0 -1 3" dir="0 0.3 -1" directional="true"/>
        <geom name="table" type="plane" size="5 5 0.1" material="table"/>
        {bodies}
      </worldbody>
      {extra}
    </mujoco>"""


def _step_with_particles(model, data, water: ParticleWater, table: TableContact) -> bool:
    """Advance the bottle and its water by one TIMESTEP. Returns whether it touched the table."""
    touched = False
    body = model.body("bottle").id
    qpos, applied = data.qpos, data.xfrc_applied[body]
    center, axis, velocity, turning = np.zeros((4, 3))
    for _ in range(water.steps_per_ms):
        x, z, tilt = qpos[:3].tolist()
        center[0], center[2] = x, z
        axis[0], axis[2] = -math.sin(tilt), math.cos(tilt)
        velocity[0], velocity[2], spin = data.qvel[:3].tolist()
        turning[1] = -spin
        force, torque = water.forces(center, axis, velocity, turning)
        fx, fz, flip = table.force(x, z, tilt, velocity[0], velocity[2], spin, water.dt)
        touched |= table.touching
        applied[0], applied[2], applied[4] = force[0] + fx, force[2] + fz, torque[1] - flip
        mujoco.mj_step(model, data)
        water.advance()
    return touched


def _has_fallen_for_good(
    model, data, fluid: ParticleWater | None, tipping_tilt: float, tipping_energy: float
) -> bool:
    """Past the balance point, without the energy to climb back over it."""
    tilt = abs(math.remainder(data.qpos[2], 2 * math.pi))
    if tilt <= tipping_tilt:
        return False
    mujoco.mj_energyPos(model, data)
    mujoco.mj_energyVel(model, data)
    energy = data.energy.sum() + (fluid.energy() if fluid else 0.0)
    return energy < tipping_energy


def simulate(
    bottle: Bottle,
    water: str,
    fill: float,
    throw: Throw | None,
    record_every: int = 0,
    spacing: float = 0.005,
    start: tuple[np.ndarray, np.ndarray] | None = None,
    fluid: ParticleWater | None = None,
) -> FlipResult:
    """Simulate a throw. If `record_every` > 0, keep the state every that many steps.

    `start` gives joint positions and velocities instead of a throw, for water already moving.
    Particle water also needs `fluid`, the water in its current state. It is used up.

    `spacing` is the distance between particles, for particle water only.

    Unless recording, stop once a fallen bottle cannot get up again. `at_rest` is then False.
    """
    model = build_model(bottle, water, fill)
    data = mujoco.MjData(model)
    # The settled water sits at the bottom, so mass and balance are those of ice.
    settled = build_model(bottle, "ice", fill)
    settled_data = mujoco.MjData(settled)
    mujoco.mj_forward(settled, settled_data)
    com_offset = settled_data.subtree_com[0, 2]  # along the axis, from the bottle's middle
    com_height = com_offset + bottle.height / 2  # above the base
    tipping_tilt = math.atan(bottle.radius / com_height)
    tipping_energy = settled.body_mass.sum() * 9.81 * math.hypot(com_height, bottle.radius)
    if start is not None:
        if (water == "particles") != (fluid is not None):
            raise ValueError("give `fluid` together with `start` for particle water only")
        data.qpos[:], data.qvel[:] = start
    else:
        data.qpos[1:3] = throw.height, throw.tilt
        # The throw sets the center-of-mass velocity; convert to that of the bottle's middle.
        # The water starts at rest relative to the bottle.
        arm_x, arm_z = -com_offset * math.sin(throw.tilt), com_offset * math.cos(throw.tilt)
        data.qvel[0] = throw.velocity_x + throw.spin * arm_z
        data.qvel[1] = throw.velocity_z - throw.spin * arm_x
        data.qvel[2] = throw.spin
    mujoco.mj_forward(model, data)

    if water == "particles":
        impact_until = -1.0
        mass_matrix = np.zeros((settled.nv, settled.nv))
        mujoco.mj_fullM(settled, settled_data, mass_matrix)
        total_mass = mass_matrix[0, 0]
        inertia = mass_matrix[2, 2] - total_mass * com_offset**2
        table = TableContact(bottle, total_mass, inertia)
        if fluid is None:
            fluid = ParticleWater(bottle, fill, spacing)
            fluid.place(
                data.body("bottle").xpos.copy(),
                data.body("bottle").xmat.reshape(3, 3).copy(),
                np.array([data.qvel[0], 0.0, data.qvel[1]]),
                np.array([0.0, -throw.spin, 0.0]),
            )

    landing = (math.nan, math.nan, math.nan)
    max_clearance = bottle.lowest_point(data.qpos[1], data.qpos[2])
    still_steps, still_pose = 0, (math.inf, math.inf, math.inf)
    times, qpos, qvel, particles = [], [], [], []
    for step in range(round(MAX_TIME / TIMESTEP)):
        if record_every and step % record_every == 0:
            times.append(data.time)
            qpos.append(data.qpos.copy())
            qvel.append(data.qvel.copy())
            if fluid:
                particles.append(np.hstack([fluid.x, fluid.v]))
        spin_before = data.qvel[2]
        if fluid:
            speed = math.hypot(*data.qvel[:2]) + abs(data.qvel[2]) * bottle.height / 2
            if (
                speed > IMPACT_SPEED
                and bottle.lowest_point(data.qpos[1], data.qpos[2]) < IMPACT_CLEARANCE
            ):
                impact_until = data.time + IMPACT_TIME
            fluid.set_impact(data.time < impact_until)
            model.opt.timestep = fluid.dt
            touching = _step_with_particles(model, data, fluid, table)
        else:
            mujoco.mj_step(model, data)
            touching = data.ncon > 0
        x, z, tilt = data.qpos[:3].tolist()
        if math.isnan(landing[0]):
            if touching:
                landing = (data.time, data.qpos[2], spin_before)
            else:
                clearance = bottle.lowest_point(data.qpos[1], data.qpos[2])
                max_clearance = max(max_clearance, clearance)
        elif (
            math.hypot(x - still_pose[0], z - still_pose[1]) < STILL_DISTANCE
            and abs(tilt - still_pose[2]) < STILL_ANGLE
        ):
            still_steps += 1
            if still_steps * TIMESTEP >= STILL_TIME:
                break
        else:
            still_steps, still_pose = 0, (x, z, tilt)
        if (
            not record_every
            and not math.isnan(landing[0])
            and step % FALLEN_CHECK_STEPS == 0
            and _has_fallen_for_good(model, data, fluid, tipping_tilt, tipping_energy)
        ):
            break

    return FlipResult(
        at_rest=still_steps * TIMESTEP >= STILL_TIME,
        rotation=float(data.qpos[2]),
        base_height=float(bottle.lowest_point(data.qpos[1], data.qpos[2])),
        max_clearance=float(max_clearance),
        duration=float(data.time),
        landing_time=float(landing[0]),
        landing_tilt=float(landing[1]),
        landing_spin=float(landing[2]),
        times=np.array(times),
        qpos=np.array(qpos),
        qvel=np.array(qvel),
        particles=np.array(particles) if particles else None,
    )
