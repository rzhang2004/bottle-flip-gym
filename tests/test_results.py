import itertools
from datetime import UTC, datetime, timedelta

import pytest

from bottle_flip_gym.results import KEY, RESULTS, load, read, record

START = datetime(2026, 1, 1, tzinfo=UTC)
DAY = timedelta(days=1)
ROW = {"experiment": "launch", "water": "ice", "fill": 0.3, "noise": 1.0, "throws": 100}


def test_measuring_again_keeps_the_old_result(tmp_path):
    path = tmp_path / "results.json"
    record([ROW | {"successes": 10}], "first", START, path)
    record([ROW | {"successes": 20}], "second", START + DAY, path)
    old, new = load(path, history=True)
    assert (old["successes"], old["is_current"]) == (10, False)
    assert old["valid_to"] == new["valid_from"]
    assert load(path) == [new] and new["valid_to"] is None
    assert load(path, as_of=START + DAY / 2) == [old]
    assert load(path, as_of=START + DAY) == [new]


def test_repeats_and_other_settings(tmp_path):
    path = tmp_path / "results.json"
    assert record([ROW | {"successes": 10}], "first", START, path) == 1
    assert record([ROW | {"successes": 10}], "again", START + DAY, path) == 0
    assert record([ROW | {"successes": 5, "noise": 0.5}], "other", START + DAY, path) == 1
    assert len(load(path)) == 2
    with pytest.raises(ValueError):
        record([ROW | {"successes": 30}], "older", START - DAY, path)


def test_saved_table_has_one_current_row_per_setting():
    versions = {}
    for row in read(RESULTS):
        versions.setdefault(tuple(row[k] for k in KEY), []).append(row)
    for rows in versions.values():
        assert [row["is_current"] for row in rows] == [False] * (len(rows) - 1) + [True]
        assert all(a["valid_to"] == b["valid_from"] for a, b in itertools.pairwise(rows))
        assert rows[-1]["valid_to"] is None
