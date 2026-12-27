"""Teach the robot arm to flip a bottle with PPO.

    uv run --group train python training/train_arm.py --fill 0.3

Training goes through three stages, each starting from the last one's policy:

1. hints in the reward and small throwing errors
2. hints and full throwing errors
3. success only, with full throwing errors

`--water particles` is slow, so give it a policy trained in slices with `--start`. The throws that
work there differ, so exploration is widened again to `--spread`.

Then the policy is measured with exploration off, without hints. Worker processes play whole
episodes with a copy of the policy, because flights take far longer than arm steps.
"""

import argparse
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from play_arm import play
from torch import nn

from bottle_flip_gym.envs.launch import FILLS

STAGES = (  # (name, share of the training time, hints, noise)
    ("hints", 0.5, True, 0.3),
    ("noise", 0.25, True, 1.0),
    ("success only", 0.25, False, 1.0),
)
EPOCHS, MINIBATCH, CLIP, MAX_KL = 8, 1024, 0.2, 0.03
LEARNING_RATE, SMOOTHING = 3e-4, 0.95
HOLD_BIAS = -1.0  # start out mostly holding on, or every episode would end at once


class Policy(nn.Module):
    def __init__(self, observations: int = 17, actions: int = 4, width: int = 64):
        super().__init__()

        def network(outputs, scale):
            layers = [
                nn.Linear(observations, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(),
                nn.Linear(width, outputs),
            ]  # fmt: skip
            for layer in layers[::2]:
                nn.init.orthogonal_(layer.weight, math.sqrt(2))
                nn.init.zeros_(layer.bias)
            nn.init.orthogonal_(layers[-1].weight, scale)
            return nn.Sequential(*layers)

        self.actor, self.critic = network(actions, 0.01), network(1, 1.0)
        self.log_std = nn.Parameter(torch.full((actions,), -0.5))
        with torch.no_grad():
            self.actor[-1].bias[3] = HOLD_BIAS

    def log_probability(self, observations, actions):
        spread = self.log_std.exp()
        z = (actions - self.actor(observations)) / spread
        return (-0.5 * z**2 - self.log_std - 0.5 * math.log(2 * math.pi)).sum(-1)

    def export(self):
        """The actor as plain arrays, for the worker processes."""
        layers = [(m.weight, m.bias) for m in self.actor if isinstance(m, nn.Linear)]
        arrays = [(w.detach().numpy().copy(), b.detach().numpy().copy()) for w, b in layers]
        return arrays, self.log_std.detach().exp().numpy().copy()


def collect(pool, workers, settings, policy, episodes, seed, explore=True):
    size = math.ceil(episodes / (8 * workers))
    tasks = [
        (settings, policy.export(), size, [seed, i], explore)
        for i in range(math.ceil(episodes / size))
    ]
    parts = pool.map(play, tasks, chunksize=1)
    arrays = [np.concatenate([part[k] for part in parts]) for k in range(5)]
    return arrays


def update(policy, optimizer, observations, actions, rewards, lengths):
    observations, actions = torch.from_numpy(observations), torch.from_numpy(actions)
    with torch.no_grad():
        values = policy.critic(observations).squeeze(-1).numpy()
        old = policy.log_probability(observations, actions)
    # Generalized advantage estimation, without discounting: episodes are short.
    advantages, end = np.zeros_like(rewards), 0
    for length in lengths:
        start, end = end, end + length
        following = running = 0.0
        for t in range(end - 1, start - 1, -1):
            running = rewards[t] + following - values[t] + SMOOTHING * running
            advantages[t], following = running, values[t]
    targets = torch.from_numpy(advantages + values)
    advantages = torch.from_numpy((advantages - advantages.mean()) / (advantages.std() + 1e-8))

    for _ in range(EPOCHS):
        for batch in torch.randperm(len(old)).split(MINIBATCH):
            new = policy.log_probability(observations[batch], actions[batch])
            ratio = (new - old[batch]).exp()
            gain = torch.min(
                ratio * advantages[batch], ratio.clamp(1 - CLIP, 1 + CLIP) * advantages[batch]
            )
            error = (policy.critic(observations[batch]).squeeze(-1) - targets[batch]) ** 2
            loss = -gain.mean() + 0.5 * error.mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
        with torch.no_grad():
            change = policy.log_probability(observations, actions) - old
            if (change.exp() - 1 - change).mean() > MAX_KL:
                break
        with torch.no_grad():
            policy.log_std.clamp_(-3.0, 0.5)


def stalled(history, patience):
    """Whether the latest rewards are less than 5% above those just before."""
    rewards = [h["reward"] for h in history[-2 * patience :]]
    enough = len(rewards) == 2 * patience
    return enough and np.mean(rewards[patience:]) < 1.05 * np.mean(rewards[:patience])


def parser():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--fill", type=float, default=0.3, help="0 to train on every fill")
    parser.add_argument("--water", choices=["slices", "ice", "particles"], default="slices")
    parser.add_argument("--spacing", type=float, default=0.007, help="m, for training in particles")
    parser.add_argument("--start", type=Path, help="policy to continue from")
    parser.add_argument("--spread", type=float, default=0.25, help="exploration after --start")
    parser.add_argument("--resume", action="store_true", help="carry on from the last save")
    parser.add_argument("--updates", type=int, default=1000)
    parser.add_argument("--episodes", type=int, default=512, help="practice flips per update")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--patience", type=int, default=0,
        help="stop if the hints stage improves less than 5%% over this many updates; 0 for never",
    )  # fmt: skip
    parser.add_argument("--measure", type=int, default=1000, help="flips per noise level, or 0")
    parser.add_argument("--output", type=Path, help="default outputs/arm_<fill>_seed<n>")
    return parser


def train(args, pool):
    """The whole training and measurement. `pool` needs a `map` method."""
    fill = args.fill or None
    name = f"fill{100 * fill:.0f}" if fill else "all"
    output = args.output or Path(f"outputs/arm_{name}_seed{args.seed}")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    policy = Policy()
    if args.start:
        policy.load_state_dict(torch.load(args.start))
        with torch.no_grad():
            policy.log_std.fill_(math.log(args.spread))
    optimizer = torch.optim.Adam(policy.parameters(), lr=LEARNING_RATE)
    history, start, count = [], time.time(), 0
    state = output.with_suffix(".state")
    if args.resume and state.exists():
        saved = torch.load(state)
        policy.load_state_dict(saved["policy"])
        optimizer.load_state_dict(saved["optimizer"])
        history = saved["history"]
        print(f"Resuming after {len(history)} updates", flush=True)

    def save(measured):
        torch.save(
            {
                "policy": policy.state_dict(),
                "optimizer": optimizer.state_dict(),
                "history": history,
            },
            state,
        )
        torch.save(policy.state_dict(), output.with_suffix(".pt"))
        output.with_suffix(".json").write_text(
            json.dumps({"measured": measured, "history": history}) + "\n"
        )

    for name, share, hints, noise in STAGES:
        settings = {"fill": fill, "water": args.water, "noise": noise, "shaped": hints}
        settings["spacing"] = args.spacing
        for _ in range(round(share * args.updates)):
            count += 1
            if count <= len(history):
                continue  # done before this run was resumed
            batch = collect(
                pool, args.workers, settings, policy, args.episodes, 1000 * args.seed + count
            )
            update(policy, optimizer, *batch[:4])
            history.append(
                {
                    "stage": name,
                    "reward": float(batch[2].sum() / len(batch[3])),
                    "success": float(batch[4].mean()),
                }
            )
            if count % 10 == 0 or args.water == "particles":
                recent = history[-10:]
                print(
                    f"{count}/{args.updates} {name}: "
                    f"reward {np.mean([h['reward'] for h in recent]):.3f}, "
                    f"landed {np.mean([h['success'] for h in recent]):.1%} while exploring, "
                    f"spread {policy.log_std.exp().detach().numpy().round(2)}, "
                    f"{(time.time() - start) / 60:.0f} min",
                    flush=True,
                )
                save([])
            if args.patience and name == STAGES[0][0] and stalled(history, args.patience):
                raise SystemExit("Progress stalled. The policy is saved.")

    measured = []
    for noise in (0.0, 0.5, 1.0) if args.measure else ():
        for one in [fill] if fill else FILLS.tolist():
            settings = {"fill": one, "water": args.water, "noise": noise, "shaped": False}
            landed = collect(
                pool, args.workers, settings, policy, args.measure, 10**6 + args.seed, False
            )[4]
            measured.append(
                {
                    "fill": round(one, 2),
                    "noise": noise,
                    "successes": int(landed.sum()),
                    "throws": len(landed),
                }
            )
            print(f"fill {one:.0%}, noise {noise}: {landed.mean():.1%} of {len(landed)}")
    save(measured)
    print(f"Saved {output}.pt and {output}.json")


def main():
    local = argparse.ArgumentParser(description=__doc__.splitlines()[0], parents=[parser()])
    local.add_argument("--workers", type=int, default=4)
    args = local.parse_args()
    with Pool(args.workers) as pool:
        train(args, pool)


if __name__ == "__main__":
    main()
