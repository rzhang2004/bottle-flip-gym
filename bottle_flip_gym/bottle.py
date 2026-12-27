"""Bottle geometry and contact parameters."""

import math
from dataclasses import dataclass

WATER_DENSITY = 1000.0  # kg/m^3


@dataclass(frozen=True)
class Bottle:
    """A straight cylindrical bottle. Defaults hold 500 ml, 20x the empty mass."""

    height: float = 0.23  # m
    radius: float = 0.0263  # m
    mass: float = 0.025  # kg, empty

    # Contact with the table. Not pinned down by the literature, so treat as uncertain.
    friction: float = 0.5
    restitution: float = 0.3

    @property
    def capacity(self) -> float:
        """Water mass when full, in kg."""
        return WATER_DENSITY * math.pi * self.radius**2 * self.height

    def lowest_point(self, center_z: float, tilt: float) -> float:
        """Height of the lowest point of the bottle above the table."""
        return center_z - (
            abs(math.cos(tilt)) * self.height / 2 + abs(math.sin(tilt)) * self.radius
        )


# The bottle used in the experiments of Nassoy et al. 2024 (arXiv:2407.20627). They quote a
# 4 cm radius, but also a measured capacity of 1 kg, which a 28 cm cylinder of that radius
# would exceed by 40%. The radius here matches the capacity, so the water masses are right.
NASSOY_BOTTLE = Bottle(height=0.28, radius=0.0337, mass=0.028)
