"""Let agents choose how full the bottle is, then flip it with the arm.

    uv run --group train python training/choose_fill.py outputs/arm_all_particles.pt

Every agent starts from the same throwing policy, trained on all fills equally, and with the same
chance of picking each fill. From then on it learns both the choice and the throw with PPO. The
only reward is 1 for a landed flip: nothing hints at which fill is best.

`--measure` instead measures how often the policy lands at each fill, without exploration.
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from play_arm import play
from train_arm import CLIP, LEARNING_RATE, Policy, update

from bottle_flip_gym.envs.launch import FILLS

CHOICE_LEARNING_RATE, CHOICE_EPOCHS = 0.04, 8


class Chooser:
    """The chance of picking each fill, learned with PPO's clipped objective."""

    def __init__(self):
        self.logits = torch.zeros(len(FILLS), requires_grad=True)
        self.optimizer = torch.optim.Adam([self.logits], lr=CHOICE_LEARNING_RATE)

    def chances(self) -> list[float]:
        chances = torch.softmax(self.logits.detach().double(), 0).numpy()
        return (chances / chances.sum()).tolist()

    def update(self, fills: np.ndarray, rewards: np.ndarray) -> None:
        if rewards.std() == 0:
            return  # all landed or all missed, so nothing to compare
        fills = torch.from_numpy(fills)
        advantages = torch.from_numpy((rewards - rewards.mean()) / rewards.std()).float()
        old = torch.log_softmax(self.logits, 0)[fills].detach()
        for _ in range(CHOICE_EPOCHS):
            ratio = (torch.log_softmax(self.logits, 0)[fills] - old).exp()
            clipped = ratio.clamp(1 - CLIP, 1 + CLIP)
            loss = -torch.min(ratio * advantages, clipped * advantages).mean()
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()


def parser():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--water", choices=["slices", "ice", "particles"], default="particles")
    parser.add_argument("--spacing", type=float, default=0.007, help="m, for particles")
    parser.add_argument("--noise", type=float, default=1.0)
    parser.add_argument("--agents", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--episodes", type=int, default=256, help="flips per agent and round")
    parser.add_argument("--measure", type=int, default=0, help="flips per fill")
    parser.add_argument("--output", type=Path, required=True)
    return parser


def load(path):
    policy = Policy()
    policy.load_state_dict(torch.load(path))
    return policy


def settings_for(args):
    return {
        "fill": None, "water": args.water, "noise": args.noise, "shaped": False,
        "spacing": args.spacing,
    }  # fmt: skip


def choose(args, pool, size=2):
    torch.set_num_threads(1)
    policies = [load(args.policy) for _ in range(args.agents)]
    optimizers = [torch.optim.Adam(p.parameters(), lr=LEARNING_RATE) for p in policies]
    choosers = [Chooser() for _ in policies]
    settings, history = settings_for(args), []
    for count in range(1, args.rounds + 1):
        chances = [chooser.chances() for chooser in choosers]
        jobs = args.episodes // size
        tasks = [
            (settings, policy.export(), size, [agent, count, job], True, chances[agent])
            for job in range(jobs)
            for agent, policy in enumerate(policies)
        ]
        parts = pool.map(play, tasks, chunksize=1)
        landed = []
        for agent, (policy, optimizer) in enumerate(zip(policies, optimizers)):
            mine = parts[agent :: args.agents]
            batch = [np.concatenate([part[k] for part in mine]) for k in range(6)]
            choosers[agent].update(batch[5], batch[4].astype(np.float64))
            update(policy, optimizer, *batch[:4])
            landed.append(float(batch[4].mean()))
            torch.save(policy.state_dict(), f"{args.output}_agent{agent}.pt")
        after = [chooser.chances() for chooser in choosers]
        history.append({"landed": landed, "chances": after})
        args.output.with_suffix(".json").write_text(json.dumps(history) + "\n")
        favorites = "  ".join(f"{FILLS[np.argmax(c)]:.0%} ({max(c):.0%} sure)" for c in after)
        print(f"{count}/{args.rounds}: favorite fills {favorites}, landed {np.mean(landed):.1%}",
              flush=True)  # fmt: skip


def measure(args, pool, size=2):
    settings, actor = settings_for(args), load(args.policy).export()
    jobs = args.measure // size
    # In order of fill, so that each machine has to settle the water at only a few of them.
    tasks = [
        (settings | {"fill": fill}, actor, size, [10**6, job], False)
        for fill in FILLS.tolist()
        for job in range(jobs)
    ]
    parts = pool.map(play, tasks, chunksize=1)
    curve = []
    for i, fill in enumerate(FILLS.tolist()):
        landed = np.concatenate([part[4] for part in parts[i * jobs : (i + 1) * jobs]])
        curve.append(
            {
                "water": args.water,
                "fill": round(fill, 2),
                "successes": int(landed.sum()),
                "throws": len(landed),
            }
        )
        print(f"{fill:.0%} fill: {landed.mean():.1%} of {len(landed)}")
    args.output.write_text(json.dumps({"noise": args.noise, "curve": curve}, indent=1) + "\n")
    print(f"Saved {args.output}")


def run(args, pool):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    (measure if args.measure else choose)(args, pool)


def main():
    local = argparse.ArgumentParser(description=__doc__.splitlines()[0], parents=[parser()])
    local.add_argument("--workers", type=int, default=4)
    args = local.parse_args()
    with Pool(args.workers) as pool:
        run(args, pool)


if __name__ == "__main__":
    main()
