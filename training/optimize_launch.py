"""Find the best throw at every fill, then measure how often it lands.

    uv run --group train python training/optimize_launch.py

1. Search: twice per fill with different seeds, screen random throws, then refine the best
   one with CMA-ES. Each candidate is scored by its success rate over noisy repeats.
   `--warm-start` replaces this stage with the throws in earlier results files.
2. Refine, in rounds: at each fill, try the throws found at every fill, then improve the
   best one with CMA-ES. Every fill gets the same budget.
3. Measure: pick the best of all refined throws at each fill, then throw it with fresh noise. Only these throws are reported, so a lucky
   score during the search cannot inflate the result.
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
from bottle_flip_gym.simulator import Throw, simulate
from bottle_flip_gym.task import FULL_TURN, add_noise, is_success, vary_contact

BOTTLE = Bottle()
SEEDS = (0, 1)
SCREEN_THROWS = 500
RESCORE_REPEATS = 8
CMA_GENERATIONS = 8
CMA_POPULATION = 8
CMA_REPEATS = 16
REFINE_STAGES = ((8, 3), (40, 1))  # (repeats, how many throws to keep)
REFINE_GENERATIONS = 10
REFINE_CMA_REPEATS = 20
SELECT_STAGES = ((10, 12), (40, 4), (150, 1))
MEASURE_REPEATS = 500
OTHER_NOISE_REPEATS = 100
DIRECT_LANDING_TILT = math.radians(45)


def throw_repeatedly(water, fill, action, noise, repeats, rng):
    """Success, and distance from upright at first touch (rad), for each noisy repeat."""
    success, miss = np.zeros(repeats, bool), np.zeros(repeats)
    for i in range(repeats):
        bottle = vary_contact(BOTTLE, rng)
        result = simulate(bottle, water, fill, add_noise(decode_throw(action), noise, rng))
        success[i] = is_success(result)
        miss[i] = abs(np.nan_to_num(result.landing_tilt) - FULL_TURN)
    return success, miss


def score(water, fill, action, noise, repeats, seed):
    """Success rate, with a tiny tie-breaker that guides the search where nothing lands."""
    success, miss = throw_repeatedly(
        water, fill, action, noise, repeats, np.random.default_rng(seed)
    )
    return success.mean() - 0.02 * np.minimum(miss / FULL_TURN, 1).mean()


def search(task):
    water, fill_index, seed, noise = task
    fill = float(FILLS[fill_index])
    rng = np.random.default_rng([seed, fill_index, 1])

    actions = rng.uniform(-1, 1, (SCREEN_THROWS, 5))
    first = np.array([score(water, fill, a, noise, 1, rng.integers(2**32)) for a in actions])
    shortlist = actions[np.argsort(-first)[: max(10, min(25, int((first > 0.5).sum())))]]
    repeat_seed = rng.integers(2**32)
    rescored = [score(water, fill, a, noise, RESCORE_REPEATS, repeat_seed) for a in shortlist]

    start = shortlist[int(np.argmax(rescored))]
    action = improve(water, fill, start, noise, 0.15, CMA_GENERATIONS, CMA_REPEATS, rng)
    return water, fill_index, action


def improve(water, fill, start, noise, step_size, generations, repeats, rng):
    """Run CMA-ES from a throw and return the improved throw."""
    optimizer = cma.CMAEvolutionStrategy(
        np.clip(start, -1, 1),
        step_size,
        {
            "bounds": [-1, 1],
            "popsize": CMA_POPULATION,
            "seed": int(rng.integers(1, 2**31)),
            "verbose": -9,
        },
    )
    for _ in range(generations):
        candidates = optimizer.ask()
        repeat_seed = rng.integers(2**32)  # same noise for the whole generation
        optimizer.tell(
            candidates,
            [-score(water, fill, a, noise, repeats, repeat_seed) for a in candidates],
        )
    # The distribution mean is a steadier choice than the luckiest single candidate.
    return np.clip(optimizer.mean, -1, 1).tolist()


def pick_best(water, fill, actions, noise, stages, rng):
    """Narrow down the throws in stages, with more repeats for the ones that remain."""
    for count, keep in stages:
        repeat_seed = rng.integers(2**32)
        scores = [score(water, fill, a, noise, count, repeat_seed) for a in actions]
        order = np.argsort(scores)[::-1][:keep]
        actions = [actions[i] for i in order]
    return actions[0]


def refine(task):
    water, fill_index, actions, noise, round_index = task
    fill = float(FILLS[fill_index])
    rng = np.random.default_rng([fill_index, 3, round_index])
    start = pick_best(water, fill, actions, noise, REFINE_STAGES, rng)
    action = improve(water, fill, start, noise, 0.12, REFINE_GENERATIONS, REFINE_CMA_REPEATS, rng)
    # Keep the start too, in case refining made it worse.
    return water, fill_index, [start, action]


def measure(task):
    water, fill_index, actions, noise, seed = task
    fill = float(FILLS[fill_index])
    rng = np.random.default_rng([fill_index, 2, seed])
    action = pick_best(water, fill, actions, noise, SELECT_STAGES, rng)

    success, miss = throw_repeatedly(water, fill, action, noise, MEASURE_REPEATS, rng)
    other = {}
    for factor in (0.5, 2.0):
        landed, _ = throw_repeatedly(water, fill, action, factor * noise, OTHER_NOISE_REPEATS, rng)
        other[str(factor * noise)] = {"successes": int(landed.sum()), "throws": len(landed)}
    return {
        "water": water,
        "fill": round(fill, 2),
        "successes": int(success.sum()),
        "throws": len(success),
        "direct_landings": int((success & (miss < DIRECT_LANDING_TILT)).sum()),
        "action": action,
        "throw": vars(decode_throw(action)),
        "same_throw_other_noise": other,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--noise", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fills", type=int, nargs="*", help="indices into FILLS; default all")
    parser.add_argument("--refine-rounds", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0, help="for the final measurement")
    parser.add_argument("--warm-start", type=Path, nargs="+", help="earlier results")
    parser.add_argument("--output", type=Path, default=Path("outputs/launch_slices.json"))
    args = parser.parse_args()
    fills = args.fills if args.fills is not None else list(range(len(FILLS)))
    start = time.time()

    def report(done, total, label):
        print(f"{label} {done}/{total}  {time.time() - start:.0f}s", flush=True)

    waters = ("slices", "ice")  # liquid first: it is slower, which keeps the workers evenly busy
    with Pool(args.workers) as pool:

        def run(label, function, tasks):
            results = []
            for item in pool.imap_unordered(function, tasks):
                results.append(item)
                report(len(results), len(tasks), label)
            return results

        pools = {water: [] for water in waters}
        if args.warm_start:
            # Throws carry over between liquid and ice only as starting points to try.
            known = [
                encode_throw(Throw(**point["throw"])).tolist()
                for path in args.warm_start
                for point in json.loads(path.read_text())["curve"]
            ]
            pools = {water: known for water in waters}
        else:
            tasks = [(w, i, s, args.noise) for w in waters for i in fills for s in SEEDS]
            for water, _, action in sorted(run("search", search, tasks)):
                pools[water].append(action)

        for round_index in range(args.refine_rounds):
            tasks = [(w, i, pools[w], args.noise, round_index) for w in waters for i in fills]
            pools = {water: [] for water in waters}
            for water, _, actions in sorted(run(f"refine{round_index + 1}", refine, tasks)):
                pools[water] += [a for a in map(list, actions) if a not in pools[water]]

        curve = run(
            "measure",
            measure,
            [(w, i, pools[w], args.noise, args.seed) for w in waters for i in fills],
        )

    curve.sort(key=lambda point: (point["water"], point["fill"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"noise": args.noise, "curve": curve}, indent=1) + "\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
