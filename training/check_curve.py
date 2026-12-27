"""Check the particle curve: do finer particles agree, and do neighboring throws do better?

    uv run --group train python training/check_curve.py

1. Spacing: repeat the first measured flips with 4 mm particles and exactly the same noise.
2. Swap: at fills near the peak, try the best throws found at 30% and 35% fill.

Results go to outputs/check_curve.jsonl, and a repeated run carries on from there.
"""

from multiprocessing import Pool
from pathlib import Path

import numpy as np
from search_throws import Runner, rounded, seed_for

from bottle_flip_gym.envs.launch import FILLS, encode_throw
from bottle_flip_gym.results import load
from bottle_flip_gym.simulator import Throw

FLIPS = 60
SPACING_FILLS, SWAP_FILLS, SWAP_FROM = (3, 5, 7, 9), (3, 4, 5, 6, 7, 8, 9), (5, 6)


def main():
    curve = load(experiment="launch", water="particles", spacing=0.005, noise=1.0)
    throws = [rounded(encode_throw(Throw(**p["details"]["throw"]))) for p in curve]
    with Pool(3) as pool:
        runner = Runner(pool, Path("outputs/check_curve.jsonl"), "particles", 1.0)

        def flip(label, spacing, pairs):
            requests = [(spacing, f, throws[t], seed_for(6, f), FLIPS) for f, t in pairs]
            return [success for success, _ in runner.flip(label, requests)]

        same = [(f, f) for f in SPACING_FILLS]
        for (f, _), a, b in zip(same, flip("5 mm", 0.005, same), flip("4 mm", 0.004, same)):
            print(
                f"{FILLS[f]:.0%} fill: {np.mean(a):.0%} at 5 mm, {np.mean(b):.0%} at 4 mm, "
                f"same outcome in {np.mean(a == b):.0%} of {FLIPS}",
                flush=True,
            )
        swaps = [(f, t) for f in SWAP_FILLS for t in SWAP_FROM if f != t]
        for (f, t), landed in zip(swaps, flip("swap", 0.005, swaps)):
            own = curve[f]["successes"] / curve[f]["throws"]
            print(
                f"{FILLS[f]:.0%} fill with the {FILLS[t]:.0%} throw: {landed.mean():.0%} "
                f"(own throw {own:.0%})"
            )


if __name__ == "__main__":
    main()
