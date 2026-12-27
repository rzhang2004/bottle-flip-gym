# Bottle Flip Gym

If an RL agent chooses how full a water bottle is and then flips it, does it rediscover the best fill? See [PLAN.md](PLAN.md) for the background, experiment design and milestones.

**Status:** milestone 6, inconclusive so far. Five RL agents that could choose any fill all chose 35%, inside the 20–40% that theory predicts. But they trained in coarse water, and their throws do not carry over to finer water, where the arm does best at 45–50% fill.

![Arm success and chosen fills](results/arm_all_fills.png)

Without the arm, the best throws found land most often at 30% fill:

![Success against fill](results/launch_particles_m4.png)

Each point is the best throw a search found at that fill, repeated 500 times with throwing errors. From 50% fill up, treat the points as minimums: a scoring bug, now fixed, hid landings there while the search ran. See section 5 of the plan.

| Robot arm at 30% fill, `slices` water | Landed in training run 1 / run 2 (1,008 flips each) |
|---|---|
| No throwing error | 89.0% / 66.0% |
| Half error | 31.7% / 40.6% |
| Full error | 23.5% / 23.8% |

## Setup

Needs [uv](https://docs.astral.sh/uv/), which installs Python 3.12 if necessary.

```bash
uv sync
uv run pytest
uv run python scripts/demo.py --fill 0.3 --water slices
```

The demo searches random throws for one that lands and saves a video in `outputs/`. Use `--water ice` for the control.

Particle water takes about 16 s per flip, so repeat a throw that is known to work:

```bash
uv run python scripts/demo.py --water particles --throw 0.934 1.459 25.1 77.9 0.594
```

## Results

The particle curve took about 3 hours and $13 on 100 rented cores from [Modal](https://modal.com). `search_throws.py` does the same on your own computer, in days:

```bash
uv run --group train --group cloud python training/search_on_modal.py --test      # estimate the cost
uv run --group train --group cloud python training/search_on_modal.py --budget 15
uv run --group train python training/search_throws.py --water ice
uv run --group train python analysis/launch_curve.py --results results/launch_particles_m4.json results/launch_ice_m4.json
```

Robot arm choosing its fill, about $12 on Modal:

```bash
uv run --group train python training/train_arm.py --fill 0 --updates 1050 --output outputs/arm_all_slices
uv run --group train --group cloud python training/train_on_modal.py train --water particles --fill 0 \
    --start outputs/arm_all_slices.pt --updates 90 --episodes 1024 --output outputs/arm --budget 10
uv run --group train --group cloud python training/train_on_modal.py choose outputs/arm.pt \
    --rounds 25 --episodes 224 --output outputs/choice --budget 3.5
uv run --group train python analysis/arm_curve.py
```

The trained policies are in `results/policies/`: `arm_all_fills.pt` is the arm trained on every fill, and `agent1.pt` to `agent5.pt` are the agents that went on to choose 35%. To film one in the coarse water it trained in:

```bash
uv run --group train python scripts/film_arm.py results/policies/arm_all_fills.pt --water particles --fill 0.35
```

Robot arm at one fill (about 2 hours of training):

```bash
uv run --group train python training/train_arm.py --fill 0.3
uv run --group train python scripts/film_arm.py outputs/arm_fill30_seed0.pt --fill 0.3 --noise 0
```

The earlier curve in the fast water model:

```bash
uv run --group train python training/optimize_launch.py --output results/new.json   # 30+ minutes
uv run --group train python analysis/launch_curve.py --results results/new.json
uv run python scripts/replay.py --fill 0.4 --water slices   # film six noisy attempts
```

`results/launch_slices.json` came from three passes, each starting from the one before:

1. `launch_slices_fixed_contact.json`: an earlier version of the search with fixed bounce and friction.
2. `launch_slices_round1.json`: two refinement rounds, with bounce and friction varying.
3. `launch_slices.json`: the best throws from both, compared again and measured with fresh noise (`--refine-rounds 0 --seed 1 --warm-start` with both files). One point was retested by hand and is marked on the chart.

## Use

```python
import gymnasium as gym
import bottle_flip_gym

env = gym.make("BottleLaunch-v0", water="slices", noise=1.0)
env.reset(seed=0)
action = env.action_space.sample()  # {"fill": 0-18, "throw": five values in [-1, 1]}
_, reward, _, _, info = env.step(action)
```

Each episode is one decision. The reward is 1 for exactly one turn, cap up to cap up, and 0 otherwise. `fill` picks from 5%, 10%, ... 95%. `throw` sets forward speed, upward speed, spin, tilt at release and release height.

`BottleFlipArm-v0` replaces the throw with a 3-joint arm that swings the bottle and lets go. The fill is set by the environment, not the agent: `gym.make("BottleFlipArm-v0", fill=0.3)`, or `fill=None` for a random one each episode.

## Limits

- The bottle moves in a plane. In `slices`, water moves only along its axis; in `particles`, water moves in 3D.
- `particles` leaves out surface tension, air, and drag along the wall. It slows the spin at 10% fill, where Nassoy et al. measured no slowdown.
- Noise levels, table friction and bounce are assumptions, set in `task.py`. Bounce and friction vary on every throw unless you pass `vary_contact=False`.
- No air drag, and the bottle is a plain cylinder.
- The arm trained in coarse 7 mm water, which slows the spin too much. Its throws are tuned to that and often fail in finer water.
- The arm moves beside the bottle's plane and cannot touch the bottle after release. In 210 checked flights the upper arm and forearm stayed clear, but by as little as 1.7 mm, and the hand's opening is not modeled.
