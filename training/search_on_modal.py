"""Run search_throws.py on rented CPU cores from Modal (https://modal.com).

    uv run --group train --group cloud python training/search_on_modal.py --test
    uv run --group train --group cloud python training/search_on_modal.py --budget 20

`--test` runs a few flips at low, middle and high fill, then estimates the cost of the full search.

Only the flips run in the cloud. The search itself, its log and its results stay on this computer,
so it must stay awake, and an interrupted run carries on from the log.

`--budget` stops the run once the estimated spend of this run reaches that many dollars. The
estimate is based on busy time and list prices, so also set a limit in Modal's own settings.
"""

import argparse
import time

import modal
import numpy as np
from search_throws import (
    CHOOSE_STAGES,
    IMPROVE,
    MEASURE_REPEATS,
    POPULATION,
    RANDOM_THROWS,
    SCREEN_STAGES,
    SHARE_IMPROVE,
    SHARE_STAGES,
    parser,
    run_job,
    run_search,
)

from bottle_flip_gym.envs.launch import FILLS

CORES, MEMORY_GB = 1.0, 0.5
# List prices in dollars per hour, checked December 2026. One Modal core is two virtual CPUs.
PRICE = CORES * 0.0000131 * 3600 + MEMORY_GB * 0.00000222 * 3600
OVERHEAD = 1.15  # allowance for starting and stopping containers

app = modal.App("bottle-flip-search")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("numpy==2.5.5", "numba==0.68.1", "mujoco==4.2.0", "gymnasium==1.4.0", "cma")
    .env({"NUMBA_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "PYTHONWARNINGS": "ignore"})
    .add_local_python_source("bottle_flip_gym", "search_throws")
)


@app.function(
    image=image,
    cpu=(CORES, CORES),
    memory=int(MEMORY_GB * 1024),
    timeout=3600,
    retries=2,
    max_containers=100,
    scaledown_window=20,
)
def run_remotely(job):
    start = time.time()
    return run_job(job), time.time() - start


class ModalPool:
    """Looks like a multiprocessing pool, but runs jobs on Modal and tracks what they cost."""

    def __init__(self, budget: float):
        self.budget, self.spent = budget, 0.0

    def imap_unordered(self, _, jobs):
        for result, seconds in run_remotely.map(jobs, order_outputs=False):
            self.spent += seconds / 3600 * PRICE * OVERHEAD
            yield result
            if self.spent >= self.budget:
                raise SystemExit(f"Stopped at the ${self.budget:.2f} budget. Progress is saved.")


def flips_per_fill(n_fills: int, known: int) -> tuple[int, int]:
    """How many coarse and fine flips the search makes at each fill."""

    def narrowing(count, stages):
        total = 0
        for repeats, keep in stages:
            total, count = total + count * repeats, keep
        return total

    starts = SCREEN_STAGES[-1][1]
    coarse = narrowing(RANDOM_THROWS + known, SCREEN_STAGES)
    coarse += starts * IMPROVE[0] * POPULATION * IMPROVE[1]
    coarse += narrowing(n_fills * (1 + starts), SHARE_STAGES)
    coarse += SHARE_IMPROVE[0] * POPULATION * SHARE_IMPROVE[1]
    return coarse, narrowing(2 + starts, CHOOSE_STAGES) + MEASURE_REPEATS


def cost_test(args):
    """Time a throw that lands fairly often, so that flips run to rest as in the real search."""
    from bottle_flip_gym.envs.launch import encode_throw
    from bottle_flip_gym.simulator import Throw

    action = encode_throw(Throw(0.9, 1.4, 25.0, 1.32, 0.595)).tolist()
    tested, flips = (1, 5, 11, 17), 4
    jobs = [
        ["particles", spacing, fill, action, 1.0, seed, 0, flips]
        for spacing in (args.search_spacing, args.spacing)
        for fill in tested
        for seed in (1, 2)
    ]
    start, seconds = time.time(), {}
    for (job, success, _), elapsed in run_remotely.map(jobs, order_outputs=False):
        seconds.setdefault((job[1], job[2]), []).append(elapsed / flips)
        print(
            f"fill {FILLS[job[2]]:.0%}, {1000 * job[1]:.0f} mm: {elapsed / flips:.1f} s per flip, "
            f"{sum(success)}/{flips} landed",
            flush=True,
        )
    print(f"Test took {time.time() - start:.0f} s, starting containers included")

    hours = 0.0
    for spacing, count in zip(
        (args.search_spacing, args.spacing), flips_per_fill(len(FILLS), 2 * len(FILLS))
    ):
        # Slightly high, because a container's first job includes compiling the solver.
        known = [np.mean(seconds[spacing, fill]) for fill in tested]
        hours += count * np.interp(range(len(FILLS)), tested, known).sum() / 3600
    test_hours = sum(map(sum, seconds.values())) * flips / 3600
    print(f"This test: about ${test_hours * PRICE * OVERHEAD:.2f}")
    print(f"Full search: {hours:.0f} core-hours, about ${hours * PRICE * OVERHEAD:.2f}")


def main():
    cloud = argparse.ArgumentParser(description=__doc__.splitlines()[0], parents=[parser()])
    cloud.add_argument("--test", action="store_true", help="estimate the cost, then stop")
    cloud.add_argument("--budget", type=float, default=20.0, help="dollars, for this run")
    args = cloud.parse_args()
    with modal.enable_output(), app.run():
        if args.test:
            cost_test(args)
        else:
            pool = ModalPool(args.budget)
            try:
                run_search(args, pool)
            finally:
                print(f"Estimated spend: ${pool.spent:.2f}")


if __name__ == "__main__":
    main()
