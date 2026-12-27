"""Plot how often the robot arm lands at each fill, and which fills the agents chose.

uv run --group train python analysis/arm_curve.py
"""

import argparse
from pathlib import Path

import numpy as np
from launch_curve import GRID, INK, MUTED, SURFACE, THEORY, differ, plt, rate, wilson_interval

from bottle_flip_gym.results import TRAINING, load, read

BLUE, ORANGE = "#257de0", "#f47230"
CURVES = (  # (particle spacing, label, color)
    (0.007, "Coarse water, used for training (7 mm)", BLUE),
    (0.005, "Finer water, used as a check (5 mm)", ORANGE),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=Path("outputs/arm_all_fills.png"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    choices = [row for row in read(TRAINING) if row["run"] == "arm_choices"]
    last = max(row["round"] for row in choices)
    chances = np.array([row["chances"] for row in choices if row["round"] == last])

    plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "sans-serif"], "font.size": 11})
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(8, 6.6), dpi=160, facecolor=SURFACE, sharex=True, height_ratios=(3, 1.3)
    )
    highest = 0
    for spacing, label, color in CURVES:
        points = load(experiment="arm", policy="arm_all_fills", spacing=spacing, noise=1.0)
        fills = [100 * p["fill"] for p in points]
        intervals = [wilson_interval(p["successes"], p["throws"]) for p in points]
        low, high = 100 * np.array(intervals).T
        highest = max(highest, high.max())
        top.fill_between(fills, low, high, color=color, alpha=0.14, lw=0)
        top.plot(
            fills, [100 * rate(p) for p in points], color=color, lw=2, marker="o", ms=7,
            mec=SURFACE, mew=1.5, label=label,
        )  # fmt: skip
        best = max(points, key=rate)
        tied = [round(100 * p["fill"]) for p in points if not differ(p, best)]
        print(f"{label}: best {100 * rate(best):.0f}% at {100 * best['fill']:.0f}% fill")
        print(f"  not distinguishable from the best: {tied}")
    top.legend(frameon=False, loc="upper right", labelcolor=INK)
    chosen = [round(fills[i]) for i in chances.argmax(1)]
    print(f"Agents chose {chosen}, with chances {chances.max(1).round(2)}")

    limit = 10 * np.ceil(highest / 10 + 1)
    top.set(ylim=(0, limit))
    top.set_title("Flips landed by the arm at each fill", loc="left", size=11, color=INK)
    top.text(
        sum(THEORY) / 2, 0.97 * limit, "Theory: 20–40%", ha="center", va="top", color=MUTED
    )  # fmt: skip
    bottom.bar(fills, 100 * chances.mean(0), width=4.2, color=BLUE)
    bottom.axhline(100 / len(fills), color=MUTED, lw=1, ls=(0, (4, 3)))
    bottom.text(99, 100 / len(fills) + 3, "Start: equal chances", ha="right", color=MUTED)
    bottom.set(ylim=(0, 100), xlim=(0, 100), xlabel="Fill (% of capacity)")
    bottom.set_title(
        f"Chance of choosing each fill after training, average of {len(chances)} agents",
        loc="left", size=11, color=INK,
    )  # fmt: skip
    for ax in (top, bottom):
        ax.axvspan(*THEORY, color="#f1f1f1", lw=0, zorder=0)
        ax.xaxis.set_major_locator(plt.MultipleLocator(10))
        ax.xaxis.set_major_formatter("{x:.0f}%")
        ax.yaxis.set_major_formatter("{x:.0f}%")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=MUTED)
        ax.xaxis.label.set_color(MUTED)
    count = len(chances)
    same = len(set(chosen)) == 1
    title = (
        f"All {count} agents chose {chosen[0]}% fill, in the water they trained in"
        if same
        else f"What {count} agents chose"
    )
    fig.text(0.065, 0.955, title, size=14, weight="bold", color=INK)
    fig.text(
        0.065, 0.918,
        f"Robot arm in 3D particle water, {points[0]['throws']} flips per point, "
        "noise level 1. Bands are 95% intervals.",
        color=MUTED,
    )  # fmt: skip
    fig.subplots_adjust(left=0.065, right=0.97, top=0.86, bottom=0.085, hspace=0.25)
    fig.savefig(args.output, facecolor=SURFACE)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
