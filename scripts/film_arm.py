"""Film consecutive flips by a trained robot arm, misses included.

uv run --group train python scripts/film_arm.py outputs/arm_fill30_seed0.pt --fill 0.3
"""

import argparse
import sys
from pathlib import Path

import gymnasium as gym
import imageio.v3 as iio
import numpy as np
import torch

import bottle_flip_gym  # noqa: F401  (registers the environments)

sys.path.insert(0, str(Path(__file__).parents[1] / "training"))
from play_arm import act
from train_arm import Policy

GREEN, RED = (0, 138, 23), (236, 70, 71)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("policy", type=Path)
    parser.add_argument("--fill", type=float, default=0.3)
    parser.add_argument("--water", choices=["slices", "ice", "particles"], default="slices")
    parser.add_argument("--spacing", type=float, default=0.007, help="m, for particles")
    parser.add_argument("--noise", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--attempts", type=int, default=6)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    policy = Policy()
    policy.load_state_dict(torch.load(args.policy))
    layers, _ = policy.export()
    env = gym.make(
        "BottleFlipArm-v0",
        fill=args.fill,
        water=args.water,
        noise=args.noise,
        spacing=args.spacing,
        render_mode="rgb_array_list",
    )
    clips, landed = [], 0
    for attempt in range(args.attempts):
        observation, _ = env.reset(seed=args.seed if attempt == 0 else None)
        done = False
        while not done:
            observation, _, done, _, info = env.step(act(layers, observation).astype(np.float32))
        frames = np.stack(env.render())[:100]
        # Hold the last frame with a green or red border.
        held = np.repeat(frames[-1:], 20, axis=0)
        color = GREEN if info["is_success"] else RED
        held[:, :8] = held[:, -8:] = color
        held[:, :, :8] = held[:, :, -8:] = color
        clips += [frames, held]
        landed += info["is_success"]
    output = args.output or Path("outputs") / f"{args.policy.stem}.mp4"
    iio.imwrite(output, np.concatenate(clips), fps=env.metadata["render_fps"])
    print(f"{landed} of {args.attempts} landed. Saved {output}")


if __name__ == "__main__":
    main()
