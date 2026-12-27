# Bottle Flip Gym: plan

**Question:** if an RL agent picks how full a water bottle is and then flips it, cap up to cap up, does it rediscover the 20–40% fill that theory predicts?

**Approach:** build one Gymnasium environment with two interchangeable water models. A fast one is for developing and pretraining. A particle fluid is for the result. Train an arm to choose a fill and throw, then compare its choice with a directly measured success-vs-fill curve.

## 1. What is already known

| Source | Claim | Basis |
|---|---|---|
| [Dekker et al. 2018](https://arxiv.org/abs/1712.08271) | 20–40% | Theory. Two criteria: lowest center of mass (18%) and greatest spin slowdown (41%), for water capacity = 20× bottle mass |
| Same paper | 25–33% | Folk wisdom, quoted in the introduction |
| [Nassoy et al. 2024](https://arxiv.org/abs/2407.20627) | 20–50% | Lowest spin at landing, in experiments and a 1D model |

Neither paper has a controlled success-rate curve. Dekker tested one water fill (39%). Nassoy says most successful tosses fell in 20–50%, but that this isn't rigorous because the authors threw the bottles themselves, and suggests robot launches. **That missing curve is what this project can add.**

The optimum also depends on the bottle. Recomputing Dekker's formulas:

| Full water mass / bottle mass | Lowest center of mass | Greatest slowdown |
|---|---|---|
| 10 | 23% | 49% |
| **20 (our default)** | **18%** | **41%** |
| 40 | 14% | 34% |

So there is no universal number to find. A stronger result is the optimum *moving* as predicted when the bottle changes.

## 2. Design decisions that decide whether the answer means anything

1. **Throws must be noisy.** In a deterministic simulator, a good agent can find a perfect throw for almost any fill, so every fill looks optimal. A best fill exists only as the one that *tolerates error* best. Noise is applied to release timing and joint commands, and we report results at several noise levels.
2. **No fill hints in the reward.** Rewarding low spin or low center of mass would build in the answer. Headline runs use success only.
3. **No fill hints in the initialization.** A standard Gaussian policy over 0–100% starts at 50%, right beside the target. Fill is a choice among 19 bins (5%, 10%, … 95%) with uniform starting probabilities.
4. **Measure the curve independently.** RL can lock onto a mediocre fill early. A fill-conditioned policy, trained on uniformly sampled fills, gives the reference curve.
5. **Run an "ice" control.** Freeze the water in place. A low center of mass alone favors low fills, so only the difference between liquid and ice shows that *sloshing* matters.
6. **Don't take the headline from the fast model.** It resembles the theory being tested, and it leaves out sideways slosh.

## 3. The gym

### Default bottle
Straight cylinder: height 23 cm, inner radius 2.63 cm, capacity 500 ml, empty mass 25 g. Fill means fraction of capacity. Real bottles have necks and shaped bases, so those come later as variants.

### Water models

| | `slices` (fast) | `particles` (reference) |
|---|---|---|
| Method | Water as sliding masses along the bottle axis, with drag and end-stops, built in MuJoCo | 3D particle fluid, two-way coupled to the bottle |
| Use | Debugging, reward checks, pretraining | Fine-tuning and all headline results |
| Weakness | No sideways slosh; masses can overlap mid-flight | Slow |

**Main technical risk: the bottle is much lighter than its water** (25 g vs about 150 g at 30%). Simple coupling, where the fluid and bottle take turns exchanging forces, tends to blow up at this ratio. The bottle's motion has to be solved together with the fluid contacts, or with small momentum-conserving substeps.

**Engine choice: a custom solver, because Genesis failed the trial.** Genesis 1.7 on this Mac, 5 mm particles, 25 g bottle at 30% fill:

| Requirement | Genesis | Custom solver (`particles.py`) |
|---|---|---|
| No particles escape over 100 violent flips | Not reached (no leak in single flights) | Pass: none |
| Momentum drift under 1% in free flight | Fail: up to 1.06 m/s, and still 0.81 m/s without gravity at a 4× smaller step | Pass: zero to rounding |
| Angular momentum drift under 1% | Fail: 2–21% | Pass: zero to rounding |
| Stable at 10%, 30%, 90% fill | Only 30% tried | Pass |
| ≤5 s per flip over a batch | Fail: about 24 s per simulated second in a batch of 16 | Pass: about 4 s with 4 workers (16 s per flip on one core) |

The likely cause is in Genesis's coupling code, which slows the motion of bodies lighter than the liquid they carry.

The custom solver is a 3D smoothed-particle fluid with an exact cylinder wall, compiled with Numba. Every push is applied equally and oppositely, in steps of about 0.06 ms. During impacts the water is made stiffer, because softer water bounced the bottle like a spring. The bottle has its own table contact (`table.py`), since MuJoCo's doesn't know about the water's weight. Not modeled: surface tension, air, and drag along the wall.

### Episode
1. Bottle starts upright, cap up, water settled. The agent picks the fill.
2. The arm swings and releases. Water moves during the swing too.
3. Flight, landing, settling. Maximum 3 s.

**Success requires all of:**
- one full rotation (360°) from the upright start to rest, counting any tilt made before release
- cap up, within 5° of vertical, on its base
- nearly motionless for 0.5 s
- no arm contact after release, and the base clears the table by at least 10 cm

The last two rules stop the agent from placing the bottle or rolling it over.

**Observations:** joint positions and velocities, bottle pose and velocity, chosen fill, time. Never the internal water state, which a real robot couldn't see.

### Environments
- `BottleLaunch-v0` (built): no arm. Actions are fill, release velocity, spin, angle and height. It is a single decision, so it is cheap and answers the physics question without arm limits interfering.
- `BottleFlipArm-v0`: planar 3-joint arm with a gripper. Actions are fill, then joint targets at 50 Hz and a release trigger.

A planar arm suits a planar flip. A Franka-style 7-joint arm is a stretch goal: human flips start near 20 rad/s, and its joint speed limits may rule that out. Check before committing.

## 4. Validation before any RL

| Test | Pass condition |
|---|---|
| Ice bottle in flight | Spin constant within 1% |
| Settled water | Correct depth, flat surface, no drift |
| Sloshing in an upright cylinder | First-mode frequency within 10% of the analytic value |
| Launch at 20 rad/s, fills 25–50% | Spin falls to 0.2–0.5 of initial, as Nassoy measured |
| Same launch, 10% fill | Behaves almost like ice |
| Tipping an ice bottle | Critical angle matches geometry within 1° |
| Particle spacing 5, 4, 3 mm | Success rates agree within error between the finest two |

At 30% fill, those spacings are roughly 1,200, 2,300 and 5,600 particles. Nassoy's comparisons use that paper's own bottle: 28 cm tall, 28 g, holding 1 kg. The paper also quotes a 4 cm radius, but a cylinder that size would hold 1.4 kg, so we use 3.4 cm to match the measured capacity.

**`particles` results:**

| Test | Result |
|---|---|
| Settled water | Pass: depth within 5%, level, no drift |
| Sloshing frequency | Pass: 1–6% above theory |
| Spin at 25%, 33%, 50% fill | 0.20, 0.18, 0.23 of initial. **33% is slightly below the 0.2–0.5 target** |
| 10% fill keeps its spin | **Fail: falls to 0.74.** Water starts spreading out between 8% and 12% fill, against 10–20% in the experiment. Nassoy's own model has the same flaw. In our default bottle, 10% fill keeps all its spin |
| Particle spacing | Pass: of 24 identical throws at 30% fill, 7, 7 and 8 landed at 5, 4 and 3 mm. The two finest agree on 23 of 24. A sample this small rules out only large differences |

Expect `particles` to slow the spin slightly too much, and to be least trustworthy below about 20% fill.

**`slices` results:** 0.24, 0.21 and 0.24 at 25%, 33% and 50% fill, and no slowdown at 10%.

Landing outcomes also depend on table friction and bounce, which these papers don't pin down. Treat them as uncertain: randomize them (built into `BottleLaunch-v0`), and report how far the optimum moves.

## 5. Training

**A. Launch only.** For each fill, optimize the throw under noise using CMA-ES, a simple black-box optimizer. This gives the first success-vs-fill curve and shows whether the task is solvable.

**B. Arm, fixed fill.** PPO at 30% in `slices`. Shaping for rotation and upright landing is allowed here, then removed. This only proves that the arm can flip.

**C. Arm, all fills.** Fill-conditioned PPO with uniformly sampled fills, pretrained in `slices` and fine-tuned in `particles`. This produces the reference curve.

**D. Agent chooses.** Fill selection and throwing are learned jointly with success-only reward, over at least 5 seeds:
- *From C's policy:* tests whether the agent selects the best fill once it can throw.
- *From scratch:* the purest version of "rediscovery", and the likeliest to stall. Run it in `slices` first.

B's 30% policy must never seed C or D, because it would bias them toward the expected answer.

**Stage A result in `slices` (preliminary):**

![Success against fill](results/launch_slices.png)

- Liquid does best on a broad plateau from about 30% to 60% fill, landing 28–39%. The two highest points, 40% and 55%, are statistically tied.
- Liquid lands about 1.7 times as often as ice between 30% and 55% fill, so sloshing helps there. Below 25% there is no clear benefit.
- This overlaps the predicted 20–40% but reaches higher. It is not a verdict: section 6 applies to `particles` only.

**Stage A result in `particles` (milestone 4):**

![Success against fill](results/launch_particles_m4.png)

- **30% fill is best, landing 82.4% of 500 throws.** No other fill ties it; 35% follows at 71.2% and 25% at 66.8%.
- Ice peaks at 22.0% and stays nearly flat up to 65% fill. At 30% fill, liquid lands about four times as often, so sloshing matters.
- The peak does not rest on one bounce or friction setting (76–88% across all of them), or on one throw: the three finalists at 30% landed 80–88% of 60 flips each.
- **From 50% fill up, the points are only lower bounds.** The search ran in 7 mm water with a scoring bug: tiny shaking from the particles kept a standing bottle from counting as at rest. In a check of the final throws, it hid 12 of 14 landings at 50–80% fill in 7 mm water, but none of 23 at 5 mm. So the measured points are right, but the search was rejecting good throws. The rule now checks whether the bottle moves, not its speed. The search has not been repeated.
- Finer particles agree (`check_curve.py`, 60 flips per fill, same noise): 90% at 5 mm and 87% at 4 mm for 30% fill, and within 5 points at 20%, 40% and 50%.
- Throws do not carry over between fills. The best throws from 30% and 35% did worse than the own throw at every fill from 20% to 50%, usually landing 0%.

**Stage B result (milestone 5):** PPO in `slices` at 30% fill, two seeds, 1,008 flips each: 89.0% / 66.0% with no throwing error, 31.7% / 40.6% with half and 23.5% / 23.8% with full error. The best direct throw found in `slices` landed 27.6% at full error.

- The arm has three joints and assumed sizes and strengths (`arm.py`). It must let go before the bottle has turned 90°. Without that rule it carried the bottle most of the way around and dropped it.
- The policy throws slightly backward, so the bottle falls beside the arm. Give the arm more room before treating this as a robot design.

Known problems to fix before milestone 4:

- **The search still misses good throws.** At 25% fill it chose a throw that lands 10–15%, while one found at 85% fill lands 29% there. Errors like this are larger than the plotted intervals.
- *(Widened before milestone 4: spin to 40 rad/s, upward speed from 0, height from 0.20 m.)* **Many winning throws sit at the edge of the allowed range**, notably maximum spin (30 rad/s) at 35–65% fill and minimum upward speed (1 m/s). Those limits may be shaping the curve, so widen them.
- **Fixed bounce values invite trick shots.** The first run found a bounce off the bottle's side that landed 55% at 25% fill, but 0% when the bounce setting changed. Bounce and friction now vary on every throw.

**Stage C and D result (milestone 6): inconclusive.**

![Arm success and chosen fills](results/arm_all_fills.png)

- One arm was trained on all fills equally: 1,050 updates in `slices`, then 82 rounds of 1,024 flips in 7 mm `particles` (the first 23 with the scoring bug).
- Five agents started from that arm with equal chances for every fill and success as the only reward. **All five chose 35%**, with 85–96% certainty. In 7 mm water that is among the arm's best fills: 25%, 30% and 35% landed 49, 56 and 54 of 100.
- **The answer changes with particle spacing.** At 5 mm, the same arm lands 1, 14 and 31 of 100 at those fills, and does best at 45–50% (45 and 40 of 100).
- The arm's swing and release are the same at every spacing, but coarse water slows the spin more. With no throwing error, bottles at 25–45% fill had turned 12–43° further at landing in 5 mm water than in 7 mm, and 7–17° further again at 4 mm. The arm tuned its throws to the coarse water.
- The agents shared one starting arm, so they are not fully independent.

To settle it, fine-tune the arm in 5 mm water, check it at 4 mm, and repeat the choice.

## 6. How we decide

Fixed before the headline runs:

- **Curve:** 19 fills × 500 noisy throws, for liquid and ice. The 95% error is at most ±4.4 points per fill.
- **Best range:** all fills statistically indistinguishable from the best one. Report the range, not just the peak.
- **Rediscovered:** the best range overlaps 20–40%, at least 4 of 5 seeds choose a fill inside the best range, and liquid beats ice there.
- **Not rediscovered:** the best range lies outside 20–40%. This is a real result if section 4 passed.
- **Inconclusive:** the curve is flat, or the answer changes with particle spacing or plausible contact settings.

**Follow-up sweeps:** noise level, bottle mass (does the optimum move as in section 1?), base radius, and arm strength. Arm strength matters because a weak arm may favor low fills simply because they are lighter.

## 7. Compute

This Mac has an A18 Pro (2 fast and 4 efficient cores) and 8 GB of memory. It suits all `slices` work and small `particles` runs.

Measured speed for `particles` at 5 mm: about 16 s per flip at 30% fill on one core, or 4 s with 4 workers. Fuller bottles are slower. Milestone 4 needs about 220 core-hours of this Mac (133 for the throw search in 7 mm particles, 86 for choosing and measuring at 5 mm): about 55 hours with 4 workers. The solver runs only on CPUs, so rent CPU cores, not a GPU. `training/search_throws.py` logs every batch, so a run can stop, resume, or move to another machine.

## 8. Milestones

| # | Deliverable | Done when |
|---|---|---|
| 1 ✅ | Project setup, `BottleLaunch-v0`, `slices`, ice control, video rendering | Gymnasium checker and ice tests pass |
| 2 ✅ | Launch optimization in `slices` | Preliminary curve; successful flips on video |
| 3 ✅ | Genesis trial, then the `particles` model | Section 3 trial gates pass; section 4 tests pass except 10% fill in Nassoy's bottle, and 33% is borderline |
| 4 ✅ | **Launch-only curve in `particles`** | Liquid and ice curves with error bars |
| 5 ✅ | Arm environment, stage B | Reliable flips at 30% fill |
| 6 (run, inconclusive) | Stages C and D | Reference curve and 5-seed fill choices |
| 7 | Sweeps and write-up | Verdict under section 6 |

Milestone 4 already answers the physics question. Milestones 5–6 answer whether RL finds it.

## 9. Setup

Python 3.12 (the system Python is 3.9.6, too old), `uv`, MuJoCo, Gymnasium, Numba, PyTorch. All publish Apple Silicon builds for Python 3.12.

```
bottle_flip_gym/
  bottle.py      geometry and contact settings
  water.py       slices and ice
  particles.py   3D particle water
  table.py       table contact for particle water
  simulator.py   one throw, release to rest
  arm.py         the robot arm holding a bottle
  task.py        success rules and throwing noise
  envs/          launch.py and arm.py
scripts/         demo video
tests/           section 4 checks
training/        throw search (local or Modal) and PPO for the arm
analysis/        success-vs-fill curve
results/         measured curves and winning throws
```
