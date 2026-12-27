"""Table contact for a bottle carrying particle water.

MuJoCo sizes contact forces by the mass it knows about, which here is only the empty bottle. It
then drives the bottle upward after an impact however much water is pressing down, which adds
energy. This contact is a plain spring and damper on each corner of the bottle's outline,
sized for the bottle together with its settled water. It can only store or absorb energy.
"""

import math

import numba as nb
import numpy as np

from .bottle import Bottle
from .water import CONTACT_FREQUENCY, damping_ratio


class TableContact:
    def __init__(self, bottle: Bottle, total_mass: float, inertia: float):
        """`total_mass` and `inertia` (about the center of mass) include the settled water."""
        r, half = bottle.radius, bottle.height / 2
        self.corners = np.array([[-r, -half], [r, -half], [-r, half], [r, half]])
        # Mass felt when pushing up at a corner of the standing bottle.
        felt = 1 / (1 / total_mass + r**2 / inertia)
        self.stiffness = felt * CONTACT_FREQUENCY**2
        self.damping = 2 * felt * CONTACT_FREQUENCY * damping_ratio(bottle.restitution)
        self.friction = bottle.friction
        self.stretch = np.zeros(4)  # sideways spring at each corner, for static friction
        self.touching = False

    def force(self, x, z, tilt, vx, vz, spin, dt):
        """Force along x and z, and torque about the bottle's middle in the flip direction."""
        fx, fz, torque, self.touching = _contact(
            x, z, tilt, vx, vz, spin, dt, self.corners, self.stretch, self.stiffness,
            self.damping, self.friction,
        )  # fmt: skip
        return fx, fz, torque


@nb.njit(cache=True)
def _contact(x, z, tilt, vx, vz, spin, dt, corners, stretch, stiffness, damping, friction):
    fx = fz = torque = 0.0
    touching = False
    c, s = math.cos(tilt), math.sin(tilt)
    for k in range(corners.shape[0]):
        # Flip rotation takes the axis from +z toward -x.
        dx = corners[k, 0] * c - corners[k, 1] * s
        dz = corners[k, 0] * s + corners[k, 1] * c
        depth = -(z + dz)
        if depth <= 0:
            stretch[k] = 0.0
            continue
        touching = True
        up = vz + spin * dx
        along = vx - spin * dz
        push = max(stiffness * depth - damping * up, 0.0)
        stretch[k] += along * dt
        grip = -stiffness * stretch[k] - damping * along
        limit = friction * push
        if abs(grip) > limit:
            grip = math.copysign(limit, grip)
            stretch[k] = -grip / stiffness  # slide: the spring only stretches as far as it holds
        fx += grip
        fz += push
        torque += dx * push - dz * grip
    return fx, fz, torque, touching
