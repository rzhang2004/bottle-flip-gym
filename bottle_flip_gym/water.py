"""Water models made of MuJoCo bodies placed inside the bottle.

`slices` cuts the water into thin disks that slide along the bottle axis, following
Nassoy et al. 2024 (arXiv:2407.20627). `ice` is the same water frozen at the bottom.
With the slices packed at the bottom, both have identical mass and inertia.

One change from the paper: each slice may only move by the height of the air gap, so the
stack keeps its order and packs without overlap at either end. The paper's slices all
travel the full height, which lets even a full bottle slosh. Slices can still overlap
mid-flight, and there is no sideways slosh.
"""

import math

from .bottle import Bottle

N_SLICES = 20
SLICE_DRAG = 10.0  # 1/s, drag force per unit mass and speed (paper: 0.01 N s/m per 1 g)
SLICE_RESTITUTION = 0.5  # rebound at the ends of the bottle (paper: 0.5)


CONTACT_FREQUENCY = 300.0  # rad/s, how stiff contacts are


def damping_ratio(restitution: float) -> float:
    """Damping ratio of a contact spring that rebounds with the given restitution.

    A contact can push but not pull, so the bodies separate as soon as the force reaches
    zero. For damping ratio z that gives exp(-z / sqrt(1 - z^2) * (pi - 2 asin z)), which
    is solved for z here by bisection. It cannot go below exp(-2), about 0.135.
    """
    if not 0.14 <= restitution < 1:
        raise ValueError(f"restitution must be in [0.14, 1), got {restitution}")
    low, high = 0.0, 1.0
    for _ in range(50):
        z = (low + high) / 2
        rebound = math.exp(-z / math.sqrt(1 - z * z) * (math.pi - 2 * math.asin(z)))
        low, high = (z, high) if rebound > restitution else (low, z)
    return z


def contact_solref(restitution: float) -> str:
    """MuJoCo contact settings that rebound with the given restitution."""
    z = damping_ratio(restitution)
    return f"{1 / (CONTACT_FREQUENCY * z)} {z}"


def _disk(radius: float, thickness: float, mass: float) -> str:
    """Inertia and look of a solid water disk centered on its body."""
    transverse = mass * (radius**2 / 4 + thickness**2 / 12)
    axial = mass * radius**2 / 2
    return (
        f'<inertial pos="0 0 0" mass="{mass}" diaginertia="{transverse} {transverse} {axial}"/>'
        f'<geom type="cylinder" size="{0.94 * radius} {thickness / 2}" class="water"/>'
    )


def ice_xml(bottle: Bottle, fill: float) -> str:
    depth = fill * bottle.height
    return (
        f'<body name="ice" pos="0 0 {(depth - bottle.height) / 2}">'
        f"{_disk(bottle.radius, depth, fill * bottle.capacity)}</body>"
    )


def slices_xml(bottle: Bottle, fill: float) -> str:
    thickness = fill * bottle.height / N_SLICES
    mass = fill * bottle.capacity / N_SLICES
    air_gap = (1 - fill) * bottle.height
    if air_gap <= 0:
        return ice_xml(bottle, fill)  # a full bottle has nowhere to slosh
    return "".join(
        f'<body name="slice{i}" pos="0 0 {(i + 0.5) * thickness - bottle.height / 2}">'
        f'<joint name="slice{i}" type="slide" axis="0 0 1" range="0 {air_gap}" limited="true" '
        f'damping="{SLICE_DRAG * mass}" solreflimit="{contact_solref(SLICE_RESTITUTION)}"/>'
        f"{_disk(bottle.radius, thickness, mass)}</body>"
        for i in range(N_SLICES)
    )


def particles_xml(bottle: Bottle, fill: float) -> str:
    return ""  # the water is simulated outside MuJoCo, in particles.py


WATER_MODELS = {"slices": slices_xml, "ice": ice_xml, "particles": particles_xml}
