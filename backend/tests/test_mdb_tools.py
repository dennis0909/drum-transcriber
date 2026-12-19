"""The evaluation split must never borrow notes from incomplete measures."""
import csv
from pathlib import Path
import pytest

from tools.paired_eval import compare, measures
from tools.restore_mdb import build


def test_skip_partial_bars_and_break_runs_at_irregular_measures():
    beats = list(enumerate([3, 4, 1, 2, 3, 4, 1, 2, 3, 1, 2, 3, 4, 1, 2]))
    groups = measures(beats)
    assert [[(r["start_sec"], r["end_sec"]) for r in g] for g in groups] == [[(2, 6)], [(9, 13)]]


def test_articulation_tolerance_and_one_to_one_matching():
    truth = [(1, "SG"), (2, "RD"), (2.01, "RD"), (3, None)]
    played = [(1, "SD"), (2.04, "RD")]
    result = compare(truth, played, .05)
    assert result["SG"]["missed"] == result["SD"]["extra"] == 1
    assert result["all"]["reference"] == 3
    assert result["all"]["matched"] == 1
    assert compare(truth, played, .02)["all"]["matched"] == 0


def test_split_must_be_complete_before_downloading(tmp_path: Path):
    path = tmp_path / "split.csv"
    with path.open("w", newline="") as out:
        csv.writer(out).writerows([["name", "role"], ["MusicDelta_A", "開發"]])
    with pytest.raises(ValueError, match="23-track"):
        build(tmp_path, path)
    assert not (tmp_path / "paired.sqlite").exists()
