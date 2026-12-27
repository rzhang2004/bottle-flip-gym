"""Add a finished run to the results table. Older results for the same settings are kept.

uv run python scripts/record_results.py outputs/launch_ice.json --experiment launch
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from bottle_flip_gym.results import RESULTS, record

COLUMNS = ("water", "fill", "noise", "successes", "throws")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file", type=Path, help="a measurement saved by a script in training/")
    parser.add_argument("--experiment", required=True, help="launch or arm")
    parser.add_argument("--policy", help="for the arm: which policy was measured")
    parser.add_argument("--spacing", type=float, help="for particles: their spacing in meters")
    parser.add_argument("--note")
    args = parser.parse_args()
    data = json.loads(args.file.read_text())
    if args.spacing is None and any(p["water"] == "particles" for p in data["curve"]):
        parser.error("--spacing is needed for particles")
    rows = [
        {"noise": data["noise"], "experiment": args.experiment, "policy": args.policy}
        | {k: point[k] for k in COLUMNS if k in point}
        | {"spacing": args.spacing if point["water"] == "particles" else None, "note": args.note}
        | {"details": {k: v for k, v in point.items() if k not in COLUMNS}}
        for point in data["curve"]
    ]
    at = datetime.fromtimestamp(args.file.stat().st_mtime).astimezone().replace(microsecond=0)
    added = record(rows, args.file.stem, at)
    print(f"Added {added} of {len(rows)} rows to {RESULTS}")


if __name__ == "__main__":
    main()
