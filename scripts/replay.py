"""Film consecutive noisy attempts at an optimized throw, misses included.

uv run python scripts/replay.py --fill 0.3 --water slices
"""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import imageio.v3 as iio
import numpy as np

import bottle_flip_gym  # noqa: F401  (registers the environments)
from bottle_flip_gym.envs.launch import FILLS, encode_throw
from bottle_flip_gym.simulator import Throw

GREEN, RED = (0, 138, 23), (236, 70, 71)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fill", type=float, default=0.3)
    parser.add_argument("--water", choices=["slices", "ice", "particles"], default="slices")
    parser.add_argument("--results", type=Path, default=Path("results/launch_slices.json"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    data = json.loads(args.results.read_text())
    points = [p for p in data["curve"] if p["water"] == args.water]
    if not points:
        raise SystemExit(f"No {args.water} results in {args.results}")
    point = min(points, key=lambda p: abs(p["fill"] - args.fill))
    action = {
        "fill": int(np.abs(FILLS - point["fill"]).argmin()),
        "throw": encode_throw(Throw(**point["throw"])),
    }
    env = gym.make(
        "BottleLaunch-v0", water=args.water, noise=data["noise"], render_mode="rgb_array_list"
    )

    clips, landed = [], []
    for attempt in range(6):
        env.reset(seed=args.seed if attempt == 0 else None)
        info = env.step(action)[4]
        landed.append(info["is_success"])
        clips.append(np.stack(env.render())[:, ::2, ::2])

    # Hold each last frame until the longest clip ends, with a green or red border.
    length = max(map(len, clips)) + 25
    for i, clip in enumerate(clips):
        clip = np.concatenate([clip, np.repeat(clip[-1:], length - len(clip), axis=0)])
        done = clip[len(clips[i]) :]
        color = GREEN if landed[i] else RED
        done[:, :6] = done[:, -6:] = color
        done[:, :, :6] = done[:, :, -6:] = color
        clips[i] = clip
    video = np.concatenate(
        [np.concatenate(clips[:3], axis=2), np.concatenate(clips[3:], axis=2)], axis=1
    )

    percent = round(100 * point["fill"])
    output = args.output or Path(f"outputs/{args.water}_{percent}_attempts.mp4")
    output.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(output, video, fps=env.metadata["render_fps"])
    print(f"{sum(landed)} of {len(landed)} landed at {percent}% fill. Saved {output}")


if __name__ == "__main__":
    main()
