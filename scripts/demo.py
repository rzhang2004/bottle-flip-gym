"""Search random throws for one that lands, then save a video of it.

    uv run python scripts/demo.py --fill 0.3 --water slices

Particle water takes several seconds per flip, so give it a throw instead of searching:

    uv run python scripts/demo.py --water particles --throw 0.934 1.459 25.1 77.9 0.594

The search has no noise by default, so finding a landing does not mean the fill is a good one.
"""

import argparse
import math
from pathlib import Path

import gymnasium as gym
import imageio.v3 as iio
import numpy as np

import bottle_flip_gym  # noqa: F401  (registers the environments)
from bottle_flip_gym.envs.launch import FILLS, encode_throw
from bottle_flip_gym.simulator import Throw


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fill", type=float, default=0.3, help="rounded to the nearest 5%%")
    parser.add_argument("--water", choices=["slices", "ice", "particles"], default="slices")
    parser.add_argument(
        "--throw",
        type=float,
        nargs=5,
        metavar=("VX", "VZ", "SPIN", "TILT", "HEIGHT"),
        help="repeat this throw instead of searching (m/s, m/s, rad/s, degrees, m)",
    )
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--max-tries", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    env = gym.make(
        "BottleLaunch-v0", water=args.water, noise=args.noise, render_mode="rgb_array_list"
    )
    env.reset(seed=args.seed)
    env.action_space.seed(args.seed)
    fill_index = int(np.abs(FILLS - args.fill).argmin())
    for attempt in range(1, args.max_tries + 1):
        action = env.action_space.sample()
        action["fill"] = fill_index
        if args.throw:
            vx, vz, spin, tilt, height = args.throw
            action["throw"] = encode_throw(Throw(vx, vz, spin, math.radians(tilt), height))
        _, _, _, _, info = env.step(action)
        if info["is_success"]:
            break
        env.reset()
    else:
        raise SystemExit(f"No landing in {args.max_tries} tries.")

    percent = round(100 * info["fill"])
    output = args.output or Path(f"outputs/{args.water}_{percent}.mp4")
    output.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(output, np.stack(env.render()), fps=env.metadata["render_fps"])
    print(f"Landed on try {attempt} at {percent}% fill: {info['throw']}")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
