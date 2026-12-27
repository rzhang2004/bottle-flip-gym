"""Measured success rates, kept with their history (a type 2 slowly changing dimension).

`results/results.json` has one row per measurement. Rows are never overwritten: measuring the same
thing again closes the old row by setting its `valid_to`, and adds a new current one. Two rows
measure the same thing when all of KEY match.

`results/training.json` has one row per training round. It is a plain log, without versions.
"""

import json
from datetime import datetime
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[1] / "results"
RESULTS, TRAINING = FOLDER / "results.json", FOLDER / "training.json"
KEY = ("experiment", "policy", "water", "spacing", "fill", "noise")
VALUES = ("successes", "throws", "details", "note")


def read(path=RESULTS):
    return json.loads(Path(path).read_text()) if Path(path).exists() else []


def write(rows, path=RESULTS):
    """One row per line, so that git shows exactly which rows changed."""
    Path(path).write_text("[\n" + ",\n".join(map(json.dumps, rows)) + "\n]\n")


def load(path=RESULTS, history=False, as_of=None, **match):
    """Rows matching every given column, by fill. Current rows only, unless `history` is set.

    `as_of`, a datetime with a time zone, gives the rows that were current at that moment.
    """
    rows = [row for row in read(path) if all(row[k] == v for k, v in match.items())]
    if as_of:
        rows = [
            row
            for row in rows
            if datetime.fromisoformat(row["valid_from"]) <= as_of
            and (row["valid_to"] is None or as_of < datetime.fromisoformat(row["valid_to"]))
        ]
    elif not history:
        rows = [row for row in rows if row["is_current"]]
    return sorted(rows, key=lambda row: row["fill"])


def record(measurements, run, at, path=RESULTS):
    """Add measurements made at time `at`. Returns how many were new; exact repeats are skipped."""
    rows = read(path)
    current = {tuple(row[k] for k in KEY): row for row in rows if row["is_current"]}
    added = 0
    for item in measurements:
        key = tuple(item.get(k) for k in KEY)
        values = {k: item.get(k) for k in VALUES}
        old = current.get(key)
        if old:
            if all(old[k] == values[k] for k in VALUES):
                continue
            if at <= datetime.fromisoformat(old["valid_from"]):
                raise ValueError(f"{key} already has a result from {old['valid_from']}, not older")
            old |= {"valid_to": at.isoformat(), "is_current": False}
        row = dict(zip(KEY, key)) | values
        row |= {"run": run, "valid_from": at.isoformat(), "valid_to": None, "is_current": True}
        rows.append(row)
        current[key] = row
        added += 1
    write(rows, path)
    return added
