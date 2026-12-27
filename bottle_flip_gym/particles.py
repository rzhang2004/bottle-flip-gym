"""Water as a 3D particle fluid (weakly compressible SPH) inside a moving bottle.

Each particle carries a fixed mass of water. Its density comes from its neighbors, and
pressure pushes particles apart wherever the water is squeezed. Pressure never pulls, so water
can split and splash.

The bottle wall is exact, not a mesh: it acts like water-filled space beyond the cylinder. How
much of a particle's neighborhood lies beyond the wall depends only on its distance from the
axis and the ends, so it is tabulated once.

Every push between two particles, or between a particle and the bottle, is applied equally and
oppositely at the same moment. Momentum is therefore conserved to rounding error. The steps are
so small (about 0.06 ms) that a 25 g bottle carrying ten times its mass in water stays stable
without artificial mass or damping of the bottle.

Not modeled: surface tension, air, and drag along the wall. All act weakly over a flip.
"""

import math
from functools import lru_cache

import numba as nb
import numpy as np

from .bottle import WATER_DENSITY, Bottle

# Sound speed sets how squeezable the water is. Real water (1500 m/s) would need far smaller
# steps. In flight, 30 m/s keeps squeezing small. During an impact that would act like a spring
# and bounce the bottle, so sound must cross the water quickly compared with the 10 ms contact.
SOUND_SPEED = 30.0  # m/s
IMPACT_CROSSINGS = 870.0  # 1/s, impact sound speed per meter of water depth
IMPACT_SOUND_SPEED = (60.0, 120.0)  # m/s, lowest and highest
SMOOTHING = 1.3  # smoothing length, in particle spacings
VISCOSITY = 0.03  # artificial viscosity coefficient, for stability
REBOUND_RATE = 10.0  # 1/s. Water re-expanding faster than this gives back little energy.
COURANT = 0.3
SETTLE_TIME = 0.4  # s
SKIN = 0.3  # extra neighbor-search range, in particle spacings
TABLE_SIZE = 400


def _wendland(q):
    """Kernel shape, without its normalization, for distance q in smoothing lengths."""
    return np.where(q < 2, (1 - q / 2) ** 4 * (2 * q + 1), 0.0)


def _wall_tables(radius: float, h: float, reach: float):
    """Share of a particle's neighborhood beyond the side wall and beyond a flat end.

    Both are tabulated against the distance to the wall, from -reach (outside) to 2h (inside).
    """
    norm = 21 / (16 * math.pi * h**3)
    distances = np.linspace(-reach, 2 * h, TABLE_SIZE)

    # Kernel integrated along one axis, as a function of distance s from that axis.
    s = (np.arange(600) + 0.5) * 2 * h / 600
    along = (np.arange(400) + 0.5) * 2 * h / 400
    projected = (
        2 * norm * _wendland(np.hypot(s[:, None], along[None]) / h).sum(1) * (along[1] - along[0])
    )
    ds = s[1] - s[0]
    side, end = np.zeros(TABLE_SIZE), np.zeros(TABLE_SIZE)
    for i, d in enumerate(distances):
        r = max(radius - d, 1e-9)
        cosine = np.clip((radius**2 - r**2 - s**2) / (2 * r * s), -1, 1)
        side[i] = (projected * s * 2 * np.arccos(cosine)).sum() * ds
        cosine = np.clip(d / s, -1, 1)
        end[i] = (projected * s * 2 * np.arccos(cosine)).sum() * ds
    return side, end


@nb.njit(cache=True, fastmath=True, error_model="numpy")
def _find_pairs(x, reach, starts, partners):
    """All pairs closer than `reach`, using a grid of cells. Returns how many, or -1 if full.

    The partners of particle i are partners[starts[i]:starts[i + 1]], each pair listed once.
    """
    n = x.shape[0]
    low = np.array([x[:, 0].min(), x[:, 1].min(), x[:, 2].min()])
    size = np.empty(3, np.int64)
    for k in range(3):
        size[k] = int((x[:, k].max() - low[k]) / reach) + 1
    cell = np.empty((n, 3), np.int64)
    head = np.full(size[0] * size[1] * size[2], -1, np.int64)
    following = np.empty(n, np.int64)
    count = 0
    for i in range(n):
        starts[i] = count
        for k in range(3):
            cell[i, k] = int((x[i, k] - low[k]) / reach)
        # Compare with the particles already placed, so each pair is found once.
        for a in range(max(cell[i, 0] - 1, 0), min(cell[i, 0] + 2, size[0])):
            for b in range(max(cell[i, 1] - 1, 0), min(cell[i, 1] + 2, size[1])):
                for c in range(max(cell[i, 2] - 1, 0), min(cell[i, 2] + 2, size[2])):
                    j = head[(a * size[1] + b) * size[2] + c]
                    while j >= 0:
                        dx, dy, dz = x[i, 0] - x[j, 0], x[i, 1] - x[j, 1], x[i, 2] - x[j, 2]
                        if dx * dx + dy * dy + dz * dz < reach * reach:
                            if count == partners.shape[0]:
                                return -1
                            partners[count] = j
                            count += 1
                        j = following[j]
        here = (cell[i, 0] * size[1] + cell[i, 1]) * size[2] + cell[i, 2]
        following[i] = head[here]
        head[here] = i
    starts[n] = count
    return count


@nb.njit(cache=True, fastmath=True, error_model="numpy")
def _forces(
    x, v, starts, partners, center, axis, velocity, turning, wall, mass, h, spacing, side, end,
    reach, rebound_rate, out,
):  # fmt: skip
    """Fill `out` with accelerations; return the force and torque on the bottle's center.

    `velocity` and `turning` are the bottle's velocity and angular velocity. `wall` holds its inner radius,
    half its height, and the sound speed.
    """
    n = x.shape[0]
    radius, half, sound = wall
    rho0 = WATER_DENSITY
    norm = 21 / (16 * math.pi * h**3)
    density = np.full(n, mass * norm)
    squeeze = np.zeros(n)  # rate of compression, 1/s
    slope = np.empty(starts[n])  # kernel derivative divided by distance
    c0, c1, inverse = mass * norm, -5 * norm / (h * h), 1 / h
    for i in range(n):
        xi, yi, zi = x[i, 0], x[i, 1], x[i, 2]
        ui, vi, wi = v[i, 0], v[i, 1], v[i, 2]
        total = rate = 0.0
        for k in range(starts[i], starts[i + 1]):
            j = np.uint64(partners[k])
            dx, dy, dz = xi - x[j, 0], yi - x[j, 1], zi - x[j, 2]
            q = math.sqrt(dx * dx + dy * dy + dz * dz) * inverse
            t = max(1 - 0.5 * q, 0.0)
            cube = t * t * t
            w = c0 * cube * t * (2 * q + 1)
            slope[k] = c1 * cube
            density[j] += w
            total += w
            closing = (ui - v[j, 0]) * dx + (vi - v[j, 1]) * dy + (wi - v[j, 2]) * dz
            closing *= slope[k] * mass / rho0
            squeeze[j] += closing
            rate += closing
        density[i] += total
        squeeze[i] += rate

    pressure = np.empty(n)  # divided by density squared
    force, torque = np.zeros(3), np.zeros(3)
    step = (2 * h + reach) / (side.shape[0] - 1)
    for i in range(n):
        rx, ry, rz = x[i, 0] - center[0], x[i, 1] - center[1], x[i, 2] - center[2]
        z = rx * axis[0] + ry * axis[1] + rz * axis[2]
        px, py, pz = rx - z * axis[0], ry - z * axis[1], rz - z * axis[2]
        r = math.sqrt(px * px + py * py + pz * pz) + 1e-12
        toward = 1.0 if z > 0 else -1.0
        side_gap, end_gap = radius - r, half - abs(z)

        side_share = side_rate = end_share = end_rate = 0.0
        if side_gap < 2 * h:
            u = max(side_gap + reach, 0.0) / step
            a = min(int(u), side.shape[0] - 2)
            side_share = side[a] + (u - a) * (side[a + 1] - side[a])
            side_rate = (side[a] - side[a + 1]) / step
        if end_gap < 2 * h:
            u = max(end_gap + reach, 0.0) / step
            a = min(int(u), end.shape[0] - 2)
            end_share = end[a] + (u - a) * (end[a + 1] - end[a])
            end_rate = (end[a] - end[a + 1]) / step
        rho = density[i] + rho0 * (side_share + end_share - side_share * end_share)
        ratio = rho / rho0
        # Speed at which the particle closes on each wall.
        sx = v[i, 0] - velocity[0] - (turning[1] * rz - turning[2] * ry)
        sy = v[i, 1] - velocity[1] - (turning[2] * rx - turning[0] * rz)
        sz = v[i, 2] - velocity[2] - (turning[0] * ry - turning[1] * rx)
        squeeze[i] += side_rate * (1 - end_share) * (sx * px + sy * py + sz * pz) / r
        squeeze[i] += (
            end_rate * (1 - side_share) * toward * (sx * axis[0] + sy * axis[1] + sz * axis[2])
        )
        p = max(rho0 * sound * sound / 7 * (ratio**7 - 1), 0.0)
        # Real water does not spring back after an impact, so let the pressure go as it re-expands.
        p /= 1 + max(-squeeze[i], 0.0) / rebound_rate
        pressure[i] = p / (rho * rho)

        # Push away from each wall; a stiff extra push stops particles that get very close.
        scale = rho0 * (pressure[i] + p / (rho0 * rho0))
        out_side = scale * side_rate * (1 - end_share)
        out_end = scale * end_rate * (1 - side_share)
        close = 0.25 * spacing
        if side_gap < close:
            out_side += sound * sound / spacing * (close - side_gap) / spacing
        if end_gap < close:
            out_end += sound * sound / spacing * (close - end_gap) / spacing
        out[i, 0] = -out_side * px / r - out_end * toward * axis[0]
        out[i, 1] = -out_side * py / r - out_end * toward * axis[1]
        out[i, 2] = -out_side * pz / r - out_end * toward * axis[2]
        fx, fy, fz = -mass * out[i, 0], -mass * out[i, 1], -mass * out[i, 2]
        force[0] += fx
        force[1] += fy
        force[2] += fz
        torque[0] += ry * fz - rz * fy
        torque[1] += rz * fx - rx * fz
        torque[2] += rx * fy - ry * fx

    drag, soft = VISCOSITY * h * sound / rho0, 0.01 * h * h
    for i in range(n):
        xi, yi, zi = x[i, 0], x[i, 1], x[i, 2]
        ui, vi, wi = v[i, 0], v[i, 1], v[i, 2]
        pi = pressure[i]
        ax = ay = az = 0.0
        for k in range(starts[i], starts[i + 1]):
            j = np.uint64(partners[k])
            dx, dy, dz = xi - x[j, 0], yi - x[j, 1], zi - x[j, 2]
            approach = (ui - v[j, 0]) * dx + (vi - v[j, 1]) * dy + (wi - v[j, 2]) * dz
            push = pi + pressure[j] - drag * approach / (dx * dx + dy * dy + dz * dz + soft)
            push *= -mass * slope[k]
            ax += push * dx
            ay += push * dy
            az += push * dz
            out[j, 0] -= push * dx
            out[j, 1] -= push * dy
            out[j, 2] -= push * dz
        out[i, 0] += ax
        out[i, 1] += ay
        out[i, 2] += az
    return force, torque


@nb.njit(cache=True, fastmath=True, error_model="numpy")
def _advance(x, v, acceleration, gravity, dt):
    """Move the particles one step; return the fastest speed relative to their average."""
    n = x.shape[0]
    mean = np.zeros(3)
    for i in range(n):
        for k in range(3):
            v[i, k] += dt * acceleration[i, k]
        v[i, 2] -= dt * gravity
        for k in range(3):
            x[i, k] += dt * v[i, k]
            mean[k] += v[i, k] / n
    fastest = 0.0
    for i in range(n):
        s = (v[i, 0] - mean[0]) ** 2 + (v[i, 1] - mean[1]) ** 2 + (v[i, 2] - mean[2]) ** 2
        fastest = max(fastest, s)
    return math.sqrt(fastest)


class ParticleWater:
    """The water in one bottle, in world coordinates."""

    def __init__(self, bottle: Bottle, fill: float, spacing: float = 0.005):
        self.bottle, self.fill, self.spacing = bottle, fill, spacing
        self.h = SMOOTHING * spacing
        self.reach = spacing  # how far outside the wall the tables extend
        self.side, self.end = _wall_tables(bottle.radius, self.h, self.reach)
        self.set_impact(False)

        # A regular grid of particles in the bottom of the bottle, relative to its middle.
        total = fill * bottle.capacity
        count = max(round(total / (WATER_DENSITY * spacing**3)), 1)
        ticks = (np.arange(-40, 40) + 0.5) * spacing
        gx, gy = np.meshgrid(ticks, ticks)
        inside = np.hypot(gx, gy) < bottle.radius - 0.4 * spacing
        layer = np.column_stack([gx[inside], gy[inside]])
        layers = math.ceil(count / len(layer))
        if (layers + 0.5) * spacing > bottle.height:  # nearly full: squeeze the layers to fit
            heights = np.linspace(0.4, bottle.height / spacing - 0.4, layers) * spacing
        else:
            heights = (np.arange(layers) + 0.5) * spacing
        grid = np.array([[*p, z - bottle.height / 2] for z in heights for p in layer])
        self.x = grid[:count].copy()
        self.v = np.zeros_like(self.x)
        self.mass = total / count  # so the water has exactly the right total mass
        self.acceleration = np.zeros_like(self.x)
        self.starts = np.empty(count + 1, np.int64)
        self.partners = np.empty(count * 60 + 100, np.uint32)
        self._moved = math.inf

    def forces(self, center, axis, velocity, turning):
        """Compute accelerations, and return the force and torque on the bottle."""
        if self._moved > 0.5 * SKIN * self.spacing:
            order = np.argsort(self.x @ axis)  # keeps neighbors close together in memory
            self.x, self.v = self.x[order].copy(), self.v[order].copy()
            reach = 2 * self.h + SKIN * self.spacing
            while _find_pairs(self.x, reach, self.starts, self.partners) < 0:
                self.partners = np.empty(2 * len(self.partners), np.uint32)
            self._moved = 0.0
        return _forces(
            self.x, self.v, self.starts, self.partners, center, axis, velocity, turning, self.wall,
            self.mass, self.h, self.spacing, self.side, self.end, self.reach, REBOUND_RATE,
            self.acceleration,
        )  # fmt: skip

    def set_impact(self, impact: bool):
        """Use stiffer water, in smaller steps, while the bottle is hitting the table."""
        sound = SOUND_SPEED
        if impact:
            sound = float(
                np.clip(IMPACT_CROSSINGS * self.fill * self.bottle.height, *IMPACT_SOUND_SPEED)
            )
        self.wall = (self.bottle.radius, self.bottle.height / 2, sound)
        # Fit a whole number of steps into each millisecond, to line up with the simulator.
        self.steps_per_ms = math.ceil(0.001 * sound / (COURANT * self.h))
        self.dt = 0.001 / self.steps_per_ms

    def place(self, center, rotation, velocity, angular_velocity):
        """Put settled water into a moving bottle, turning along with it."""
        local = settled_positions(self.bottle, self.fill, self.spacing)
        self.x = local @ rotation.T + center
        self.v = velocity + np.cross(angular_velocity, self.x - center)
        self._moved = math.inf

    def carry(self, old, new):
        """Move the water rigidly along when its bottle jumps from one state to another.

        Each state is (x, z, tilt, vx, vz, spin) of the bottle's middle. Motion of the water
        relative to the bottle is kept.
        """
        turn = new[2] - old[2]
        c, s = math.cos(turn), math.sin(turn)
        # Flip rotation takes +z toward -x.
        rotation = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])

        def rigid(state, offset):
            swept = np.cross([0.0, -state[5], 0.0], offset)
            return np.array([state[3], 0.0, state[4]]) + swept

        offset = self.x - [old[0], 0.0, old[1]]
        relative = (self.v - rigid(old, offset)) @ rotation.T
        offset = offset @ rotation.T
        self.x = offset + [new[0], 0.0, new[1]]
        self.v = rigid(new, offset) + relative
        self._moved = math.inf

    def energy(self, gravity: float = 9.81) -> float:
        """Kinetic plus gravitational energy."""
        return self.mass * float(0.5 * (self.v**2).sum() + gravity * self.x[:, 2].sum())

    def advance(self, gravity: float = 9.81):
        self._moved += self.dt * _advance(self.x, self.v, self.acceleration, gravity, self.dt)


@lru_cache(maxsize=32)
def settled_positions(bottle: Bottle, fill: float, spacing: float) -> np.ndarray:
    """Water at rest in a standing bottle, relative to the bottle's middle."""
    water = ParticleWater(bottle, fill, spacing)
    center, axis = np.zeros(3), np.array([0.0, 0.0, 1.0])
    for _ in range(round(SETTLE_TIME / water.dt)):
        water.forces(center, axis, np.zeros(3), np.zeros(3))
        water.v *= 1 - 20 * water.dt  # drag, only while settling
        water.advance()
    return water.x
