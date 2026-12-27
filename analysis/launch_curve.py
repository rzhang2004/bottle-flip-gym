"""Plot success against fill for liquid and ice, and report the best range of fills.

uv run --group train python analysis/launch_curve.py
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e4e4e4"
SERIES = {
    "slices": ("Liquid water", "#257de0"),
    "particles": ("Liquid water", "#257de0"),
    "ice": ("Ice control", "#f47230"),
}
MODEL_NAMES = {"slices": "Fast water model", "particles": "3D particle water"}
THEORY = (20, 40)  # percent, Dekker et al. 2018


def wilson_interval(successes, throws, z=1.96):
    p = successes / throws
    middle = (p + z * z / (2 * throws)) / (1 + z * z / throws)
    half = z * math.sqrt(p * (1 - p) / throws + z * z / (4 * throws**2)) / (1 + z * z / throws)
    return middle - half, middle + half


def differ(a, b, z=1.96):
    """Two-proportion z-test at the 5% level."""
    pooled = (a["successes"] + b["successes"]) / (a["throws"] + b["throws"])
    error = math.sqrt(pooled * (1 - pooled) * (1 / a["throws"] + 1 / b["throws"]))
    gap = abs(a["successes"] / a["throws"] - b["successes"] / b["throws"])
    return error > 0 and gap / error > z


def rate(point):
    return point["successes"] / point["throws"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--results", type=Path, nargs="+", default=[Path("results/launch_slices.json")]
    )
    parser.add_argument("--output", type=Path, help="default: next to the first results file")
    args = parser.parse_args()
    files = [json.loads(path.read_text()) for path in args.results]
    data = files[0] | {"curve": [point for file in files for point in file["curve"]]}

    plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "sans-serif"], "font.size": 11})
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=160, facecolor=SURFACE)
    ax.axvspan(*THEORY, color="#f1f1f1", lw=0, zorder=0)
    top = 0
    for water, (label, color) in SERIES.items():
        points = [p for p in data["curve"] if p["water"] == water]
        if not points:
            continue
        fills = [100 * p["fill"] for p in points]
        rates = [100 * rate(p) for p in points]
        bounds = [wilson_interval(p["successes"], p["throws"]) for p in points]
        low, high = ([100 * b[i] for b in bounds] for i in (0, 1))
        top = max(top, *high)
        ax.fill_between(fills, low, high, color=color, alpha=0.14, lw=0)
        ax.plot(
            fills, rates, color=color, lw=2, marker="o", ms=7, mec=SURFACE, mew=1.5, label=label
        )

        best = max(points, key=rate)
        tied = [round(100 * p["fill"]) for p in points if not differ(p, best)]
        if water != "ice":
            ax.annotate(
                f"{100 * rate(best):.0f}% at {100 * best['fill']:.0f}% fill",
                (100 * best["fill"], 100 * rate(best)),
                xytext=(0, 12),
                textcoords="offset points",
                ha="center",
                color=INK,
                weight="bold",
            )
        print(f"{label}: best {100 * rate(best):.1f}% at {100 * best['fill']:.0f}% fill")
        print(f"  fills not distinguishable from the best: {tied}")
        for p in points:
            others = "  ".join(
                f"noise {k}: {100 * v['successes'] / v['throws']:.0f}%"
                for k, v in p.get("same_throw_other_noise", {}).items()
            )
            direct = 100 * p["direct_landings"] / max(p["successes"], 1)
            print(
                f"  {100 * p['fill']:3.0f}%  {100 * rate(p):5.1f}%  direct {direct:3.0f}%  {others}"
            )

    for point in data.get("retests", []):
        x, y = 100 * point["fill"], 100 * rate(point)
        color = SERIES[point["water"]][1]
        ax.plot(x, y, marker="o", ms=8, mfc=SURFACE, mec=color, mew=2, ls="none", zorder=5)
        ax.annotate(
            f"Retest, better throw: {y:.0f}%",
            (x, y),
            xytext=(0, 92),
            textcoords="offset points",
            ha="center",
            color=INK,
            arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8, "shrinkB": 6},
        )
        print(f"Retest at {x:.0f}% fill: {y:.1f}% of {point['throws']}")

    top = min(100, 10 * math.ceil(top / 10 + 0.7))
    ax.text(sum(THEORY) / 2, 0.97 * top, "Theory: 20–40%", ha="center", va="top", color=MUTED)
    ax.set(xlim=(0, 100), ylim=(0, top), xlabel="Fill (% of capacity)")
    ax.xaxis.set_major_locator(plt.MultipleLocator(10))
    ax.xaxis.set_major_formatter("{x:.0f}%")
    ax.yaxis.set_major_formatter("{x:.0f}%")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=MUTED)
    ax.xaxis.label.set_color(MUTED)
    ax.legend(frameon=False, loc="upper right", labelcolor=INK)
    fig.text(
        0.065, 0.95, "Flips landed with the best throw found at each fill", size=14, weight="bold",
        color=INK,
    )  # fmt: skip
    throws = data["curve"][0]["throws"]
    model = next(MODEL_NAMES[p["water"]] for p in data["curve"] if p["water"] in MODEL_NAMES)
    fig.text(
        0.065, 0.905,
        f"{model}, {throws} noisy throws per point, noise level {data['noise']:g}. "
        "Bands are 95% intervals.",
        color=MUTED,
    )  # fmt: skip
    fig.subplots_adjust(left=0.065, right=0.97, top=0.87, bottom=0.12)
    output = args.output or args.results[0].with_suffix(".png")
    fig.savefig(output, facecolor=SURFACE)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
