"""Find the best throw at every fill in particle water, then measure how often it lands.

    uv run --group train python training/search_throws.py --water particles

Particle flips are slow, so the search uses coarse particles (7 mm) and only the final choice and
measurement use the validated 5 mm. All fills get the same budget:

1. Screen: try random throws, plus throws that worked in the fast water model.
2. Improve: run CMA-ES from the best two.
3. Share: at each fill, try the throws found at every fill, then run CMA-ES from the best one.
4. Choose: compare the finalists in fine particles.
5. Measure: throw the winner with fresh noise. Only this is reported, so a lucky score during the
   search cannot inflate the result.

Every batch of flips is appended to a log as it finishes. Running the same command again reuses
the log and carries on where it stopped.
"""

import argparse
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import cma
import numpy as np

from bottle_flip_gym.bottle import Bottle
from bottle_flip_gym.envs.launch import FILLS, decode_throw, encode_throw
from bottle_flip_gym.results import load
from bottle_flip_gym.simulator import Throw, simulate
from bottle_flip_gym.task import FULL_TURN, add_noise, is_success, vary_contact

RANDOM_THROWS = 150
SCREEN_STAGES = ((2, 20), (8, 2))  # (repeats, how many throws to keep)
SHARE_STAGES = ((6, 6), (30, 1))
CHOOSE_STAGES = ((60, 1),)
POPULATION = 8
IMPROVE = (8, 12, 0.2)  # generations, repeats, starting step size
SHARE_IMPROVE = (8, 16, 0.12)
MEASURE_REPEATS = 500
BATCH = 10  # flips per job
DIRECT_LANDING_TILT = math.radians(45)


def run_job(job):
    """Repeat one throw. Repeat number k always gets the same noise for the same seed."""
    water, spacing, fill_index, action, noise, seed, first, count = job
    success, miss = [], []
    for k in range(first, first + count):
        rng = np.random.default_rng([seed, k])
        bottle = vary_contact(Bottle(), rng)
        throw = add_noise(decode_throw(np.array(action)), noise, rng)
        result = simulate(bottle, water, float(FILLS[fill_index]), throw, spacing=spacing)
        success.append(bool(is_success(result)))
        miss.append(round(abs(float(np.nan_to_num(result.landing_tilt)) - FULL_TURN), 4))
    return job, success, miss


class Runner:
    """Runs jobs in parallel and remembers every result on disk."""

    def __init__(self, pool, log: Path, water: str, noise: float):
        self.pool, self.log, self.water, self.noise = pool, log, water, noise
        self.known, self.start = {}, time.time()
        log.parent.mkdir(parents=True, exist_ok=True)
        if log.exists():
            for line in log.read_text().splitlines():
                try:
                    job, success, miss = json.loads(line)
                except json.JSONDecodeError:
                    continue  # cut off when the last run stopped
                self.known[json.dumps(job)] = success, miss

    def flip(self, label, requests):
        """For each (spacing, fill index, action, seed, repeats): success and miss arrays."""
        jobs = [
            [
                [self.water, spacing, fill, list(action), self.noise, seed, first, count]
                for first in range(0, repeats, BATCH)
                for count in [min(BATCH, repeats - first)]
            ]
            for spacing, fill, action, seed, repeats in requests
        ]
        missing = {json.dumps(j): j for group in jobs for j in group}
        missing = [j for key, j in missing.items() if key not in self.known]
        missing.sort(key=lambda job: -job[2])  # slowest first, to keep the workers evenly busy
        with self.log.open("a") as log:
            for done, result in enumerate(self.pool.imap_unordered(run_job, missing), 1):
                log.write("\n" * (done == 1) + json.dumps(result) + "\n")
                log.flush()
                self.known[json.dumps(result[0])] = result[1], result[2]
                if done % 20 == 0 or done == len(missing):
                    minutes = (time.time() - self.start) / 60
                    print(f"{label}: {done}/{len(missing)} jobs, {minutes:.0f} min", flush=True)
        return [
            tuple(
                np.concatenate([self.known[json.dumps(j)][part] for j in group]) for part in (0, 1)
            )
            for group in jobs
        ]

    def score(self, label, requests):
        """Success rates, with a tiny tie-breaker that guides the search where nothing lands."""
        return [
            float(success.mean() - 0.02 * np.minimum(miss / FULL_TURN, 1).mean())
            for success, miss in self.flip(label, requests)
        ]


def seed_for(*key: int) -> int:
    return int(np.random.default_rng(key).integers(2**31))


def narrow(runner, label, pools, stages, spacing, key):
    """At every fill, drop the worst throws in stages, with more repeats for those that remain."""
    for stage, (repeats, keep) in enumerate(stages):
        requests = [
            (spacing, fill, action, seed_for(key, stage, fill), repeats)
            for fill, actions in pools.items()
            for action in actions
        ]
        scores = iter(runner.score(f"{label} {stage + 1}/{len(stages)}", requests))
        ranked = {
            f: sorted(((next(scores), a) for a in acts), reverse=True) for f, acts in pools.items()
        }
        pools = {fill: [action for _, action in pairs[:keep]] for fill, pairs in ranked.items()}
    return pools


def improve(runner, label, pools, settings, spacing, key):
    """Run CMA-ES from every throw, all fills in step. Returns the improved throws."""
    generations, repeats, step_size = settings
    searches = []
    for fill, actions in pools.items():
        for i, action in enumerate(actions):
            options = {
                "bounds": [-1, 1],
                "popsize": POPULATION,
                "seed": seed_for(key, fill, i) + 1,
                "verbose": -9,
            }
            searches.append((fill, cma.CMAEvolutionStrategy(action, step_size, options)))
    for generation in range(generations):
        asked = [[rounded(c) for c in optimizer.ask()] for _, optimizer in searches]
        requests = [
            (spacing, fill, action, seed_for(key, 100 + generation, fill), repeats)
            for (fill, _), candidates in zip(searches, asked)
            for action in candidates
        ]
        scores = runner.score(f"{label} {generation + 1}/{generations}", requests)
        for i, (_, optimizer) in enumerate(searches):
            mine = scores[i * POPULATION : (i + 1) * POPULATION]
            optimizer.tell([np.array(a) for a in asked[i]], [-s for s in mine])
    improved = {fill: [] for fill in pools}
    for fill, optimizer in searches:
        # The distribution mean is a steadier choice than the luckiest single candidate.
        improved[fill].append(rounded(optimizer.mean))
    return improved


def rounded(action):
    return [round(float(a), 5) for a in np.clip(action, -1, 1)]


def parser():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--water", choices=["particles", "ice", "slices"], default="particles")
    parser.add_argument("--noise", type=float, default=1.0)
    parser.add_argument("--fills", type=int, nargs="*", help="indices into FILLS; default all")
    parser.add_argument("--search-spacing", type=float, default=0.007)
    parser.add_argument("--spacing", type=float, default=0.005)
    parser.add_argument(
        "--start-from", default="launch_slices", help="a run in results/results.json"
    )
    parser.add_argument("--log", type=Path, help="default outputs/search_<water>.jsonl")
    parser.add_argument("--output", type=Path, help="default outputs/launch_<water>.json")
    return parser


def run_search(args, pool):
    """The whole search and measurement. `pool` needs an `imap_unordered` method."""
    fills = args.fills if args.fills is not None else list(range(len(FILLS)))
    log = args.log or Path(f"outputs/search_{args.water}.jsonl")
    output = args.output or Path(f"outputs/launch_{args.water}.json")

    known = load(experiment="launch", run=args.start_from, history=True)
    if not known:
        raise SystemExit(f"No run called {args.start_from} in the results table")
    known = [rounded(encode_throw(Throw(**point["details"]["throw"]))) for point in known]
    coarse, fine = args.search_spacing, args.spacing

    runner = Runner(pool, log, args.water, args.noise)
    pools = {}
    for fill in fills:
        rng = np.random.default_rng([fill, 1])
        pools[fill] = known + [rounded(a) for a in rng.uniform(-1, 1, (RANDOM_THROWS, 5))]
    pools = narrow(runner, "screen", pools, SCREEN_STAGES, coarse, 1)
    improved = improve(runner, "improve", pools, IMPROVE, coarse, 2)

    everyone = [a for fill in fills for a in pools[fill][:1] + improved[fill]]
    shared = {fill: list(everyone) for fill in fills}
    shared = narrow(runner, "share", shared, SHARE_STAGES, coarse, 3)
    final = improve(runner, "share-improve", shared, SHARE_IMPROVE, coarse, 4)

    finalists = {fill: shared[fill] + final[fill] + improved[fill] for fill in fills}
    chosen = narrow(runner, "choose", finalists, CHOOSE_STAGES, fine, 5)
    requests = [(fine, f, chosen[f][0], seed_for(6, f), MEASURE_REPEATS) for f in fills]
    measured = runner.flip("measure", requests)

    curve = [
        {
            "water": args.water,
            "fill": round(float(FILLS[fill]), 2),
            "successes": int(success.sum()),
            "throws": len(success),
            "direct_landings": int((success & (miss < DIRECT_LANDING_TILT)).sum()),
            "throw": vars(decode_throw(np.array(chosen[fill][0]))),
        }
        for fill, (success, miss) in zip(fills, measured)
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"noise": args.noise, "curve": curve}, indent=1) + "\n")
    print(f"Saved {output}")


def main():
    local = argparse.ArgumentParser(description=__doc__.splitlines()[0], parents=[parser()])
    local.add_argument("--workers", type=int, default=4)
    args = local.parse_args()
    with Pool(args.workers) as pool:
        run_search(args, pool)


if __name__ == "__main__":
    main()
