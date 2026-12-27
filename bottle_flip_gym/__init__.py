"""Gymnasium environments for flipping a partly filled water bottle."""

from gymnasium.envs.registration import register

from .bottle import Bottle

register(id="BottleLaunch-v0", entry_point="bottle_flip_gym.envs:BottleLaunchEnv")
register(id="BottleFlipArm-v0", entry_point="bottle_flip_gym.envs:BottleFlipArmEnv")

__all__ = ["Bottle"]
