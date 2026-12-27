"""Run train_arm.py or choose_fill.py on rented CPU cores from Modal (https://modal.com).

    uv run --group train --group cloud python training/train_on_modal.py train --water particles \
        --fill 0 --start outputs/arm_all_slices.pt --updates 90 --output outputs/arm --budget 5
    uv run --group train --group cloud python training/train_on_modal.py choose \
        outputs/arm.pt --output outputs/choice --budget 3.5

After `train` or `choose` come the options of train_arm.py or choose_fill.py.

Everything runs in the cloud, so this computer may sleep once the run has started. Progress is
kept after every round in the Modal volume `bottle-flip-arm`, under the name of `--output`:

    modal volume ls bottle-flip-arm
    modal volume get bottle-flip-arm arm.json outputs/

`modal app list` shows running apps, and `modal app stop <id>` stops one.

`--budget` stops the run once its estimated spend reaches that many dollars. The estimate counts
every machine for the whole time, idle or not, at list prices.
"""

import argparse
import time
from pathlib import Path

import modal
from play_arm import play

CORES, MEMORY_GB = 1.0, 0.5  # half a core costs the same per flip, and takes twice as long
MACHINES = 64
# List prices in dollars per hour, checked December 2026. One Modal core is two CPU threads.
CORE_PRICE, MEMORY_PRICE = 0.0000131 * 3600, 0.00000222 * 3600
PRICE = CORES * CORE_PRICE + MEMORY_GB * MEMORY_PRICE
LEARNER_PRICE = 3 * (CORE_PRICE + MEMORY_PRICE)  # three times as much, but never interrupted

app = modal.App("bottle-flip-arm")
volume = modal.Volume.from_name("bottle-flip-arm", create_if_missing=True)
base = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("numpy==2.5.5", "numba==0.68.1", "mujoco==4.2.0", "gymnasium==1.4.0")
    .env({"NUMBA_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "PYTHONWARNINGS": "ignore"})
)
player = base.add_local_python_source("bottle_flip_gym", "play_arm")
learner = base.uv_pip_install(
    "torch==2.16.0", index_url="https://download.pytorch.org/whl/cpu"
).add_local_python_source("bottle_flip_gym", "play_arm", "train_arm", "choose_fill")


@app.function(
    image=player,
    cpu=(CORES, CORES),
    memory=int(MEMORY_GB * 1024),
    timeout=1800,
    retries=2,
    max_containers=MACHINES,
    scaledown_window=60,
)
def play_remotely(task):
    start = time.time()
    return play(task), time.time() - start


class ModalPool:
    """Looks like a multiprocessing pool, but plays on Modal and tracks what it costs."""

    def __init__(self, budget: float, ledger: Path):
        self.budget, self.ledger = budget, ledger
        # Carry on counting if this run was restarted.
        self.before = float(ledger.read_text()) if ledger.exists() else 0.0
        self.start = time.time()

    @property
    def spent(self) -> float:
        hours = (time.time() - self.start) / 3600
        return self.before + hours * (MACHINES * PRICE + LEARNER_PRICE)

    def map(self, _, tasks, chunksize=1):
        volume.commit()  # keeps what was saved after the last round
        if self.spent >= self.budget:
            raise SystemExit(f"Stopped at the ${self.budget:.2f} budget. Progress is saved.")
        start = time.time()
        results = list(play_remotely.map(tasks))
        self.ledger.write_text(str(self.spent))
        volume.commit()
        slowest = max(seconds for _, seconds in results)
        print(
            f"  {time.time() - start:.0f} s for the flips, slowest job {slowest:.0f} s, "
            f"${self.spent:.2f} so far",
            flush=True,
        )
        return [result for result, _ in results]


@app.function(
    image=learner,
    cpu=1.0,
    memory=1024,
    timeout=5 * 3600,
    nonpreemptible=True,
    volumes={"/progress": volume},
)
def learn(step: str, options: dict, policy: bytes | None, budget: float):
    """Runs the whole training. Calls `play_remotely` for the flips."""
    import choose_fill
    import train_arm

    name = options["output"]
    options["output"] = Path("/progress") / name
    if policy is not None:
        start = Path("/tmp/start.pt")
        start.write_bytes(policy)
        options["start" if step == "train" else "policy"] = start
    pool = ModalPool(budget, Path(f"/progress/{name}.spent"))
    args = argparse.Namespace(**options, workers=MACHINES)
    ending = "crashed"
    try:
        (train_arm.train if step == "train" else choose_fill.run)(args, pool)
        ending = "finished"
    except SystemExit as reason:
        ending = str(reason)
    finally:
        Path(f"/progress/{name}.ending").write_text(f"{ending} Estimated ${pool.spent:.2f}.\n")
        volume.commit()
        print(ending, flush=True)


def main():
    import choose_fill
    import train_arm

    cloud = argparse.ArgumentParser(description=__doc__.splitlines()[0], add_help=False)
    cloud.add_argument("step", choices=["train", "choose"])
    cloud.add_argument("--budget", type=float, default=1.0, help="dollars, for this run")
    step = cloud.parse_known_args()[0].step
    details = {"train": train_arm.parser, "choose": choose_fill.parser}[step]
    options = vars(argparse.ArgumentParser(parents=[cloud, details()]).parse_args())
    del options["step"]
    if step == "train":
        options["resume"] = True  # in case Modal has to restart it
    budget = options.pop("budget")
    if options["output"] is None:
        raise SystemExit("--output is needed")
    name = options["output"] = options["output"].name
    if any(entry.path.split(".")[0] == name for entry in volume.listdir("/")):
        raise SystemExit(f"{name} is already in the volume. Choose another --output.")
    key = "start" if step == "train" else "policy"
    path, options[key] = options[key], None
    with modal.enable_output(), app.run(detach=True):
        learn.spawn(step, options, path.read_bytes() if path else None, budget)
        print(f"Started {name}. App {app.app_id}")


if __name__ == "__main__":
    main()
