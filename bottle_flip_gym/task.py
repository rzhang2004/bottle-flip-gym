"""What counts as a successful flip, and how imprecise throws are."""

import math
from dataclasses import replace

import numpy as np

from .bottle import Bottle
from .simulator import FlipResult, Throw

FULL_TURN = 2 * math.pi
MAX_FINAL_TILT = math.radians(5)
MIN_CLEARANCE = 0.10  # m
MAX_BASE_HEIGHT = 0.005  # m, so the bottle is standing on the table

# Standard deviation of throwing error at noise=1. These are assumptions, not measurements
# of people or robots, so results should be reported over a range of noise levels.
VELOCITY_NOISE = 0.1  # m/s, each axis
SPIN_NOISE = 1.0  # rad/s
TILT_NOISE = math.radians(3)
HEIGHT_NOISE = 0.01  # m

# How bouncy and grippy the landing is varies from throw to throw, because the real values are
# uncertain. With fixed values, the best "flip" can be a trick bounce that works only for
# those exact numbers. A small grid keeps the compiled models reusable.
RESTITUTIONS = (0.2, 0.3, 0.45)
FRICTIONS = (0.3, 0.5, 0.8)


def is_success(result: FlipResult) -> bool:
    """Exactly one turn from upright to upright, thrown clear of the table, and at rest."""
    return (
        result.at_rest
        and abs(result.rotation - FULL_TURN) < MAX_FINAL_TILT
        and abs(result.base_height) < MAX_BASE_HEIGHT
        and result.max_clearance >= MIN_CLEARANCE
    )


def vary_contact(bottle: Bottle, rng: np.random.Generator) -> Bottle:
    return replace(
        bottle,
        restitution=RESTITUTIONS[rng.integers(len(RESTITUTIONS))],
        friction=FRICTIONS[rng.integers(len(FRICTIONS))],
    )


def add_noise(throw: Throw, noise: float, rng: np.random.Generator) -> Throw:
    error = (noise * rng.standard_normal(5)).tolist()
    return replace(
        throw,
        velocity_x=throw.velocity_x + VELOCITY_NOISE * error[0],
        velocity_z=throw.velocity_z + VELOCITY_NOISE * error[1],
        spin=throw.spin + SPIN_NOISE * error[2],
        tilt=throw.tilt + TILT_NOISE * error[3],
        height=throw.height + HEIGHT_NOISE * error[4],
    )
