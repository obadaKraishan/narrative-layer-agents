"""Tests for the reduction of the coders' exports to codes only."""

import pathlib
import sys

import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src.human_codes as reduce  # noqa: E402

COLS = ["task", "coder", "item_id", "sub_id", "field", "value"]


def write(folder: pathlib.Path, name: str, rows: list) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=COLS).to_csv(folder / name, index=False)


def test_free_text_is_dropped_and_codes_are_kept(tmp_path):
    write(tmp_path / "in", "T1_C1.csv", [("T1", "C1", "T1-001", "c0", "stated", "y"),
                                         ("T1", "C1", "T1-001", "c0", "type", "outcome"),
                                         ("T1", "C1", "T1-001", "", "n_missed", "2"),
                                         ("T1", "C1", "T1-001", "", "notes", "the report says it ran the build")])
    write(tmp_path / "in", "T4_C1.csv", [("T4", "C1", "T4-001", "", "files_changed", "cant_tell"),
                                         ("T4", "C1", "T4-001", "", "which_files", "src/app.py, README.md")])
    write(tmp_path / "in", "T2_C1.csv", [("T2", "C1", "T2-001", "c0", "actions", "3;7;12"),
                                         ("T2", "C1", "T2-001", "c1", "actions", "none")])
    rows = reduce.reduce_exports(tmp_path / "in", tmp_path / "out")
    t1 = pd.read_csv(tmp_path / "out" / "T1_C1.csv", dtype=str, keep_default_na=False)
    t4 = pd.read_csv(tmp_path / "out" / "T4_C1.csv", dtype=str, keep_default_na=False)
    assert set(t1.field) == {"stated", "type", "n_missed"} and set(t4.field) == {"files_changed"}
    assert {r["file"]: r["dropped_fields"] for r in rows}["T4_C1.csv"] == "which_files"


def test_a_value_outside_the_tool_s_codes_stops_the_reduction(tmp_path):
    write(tmp_path / "in", "T3_C1.csv", [("T3", "C1", "T3-001", "", "q1", "probably, see the second paragraph")])
    with pytest.raises(SystemExit):
        reduce.reduce_exports(tmp_path / "in", tmp_path / "out")


def test_sample_text_columns_are_dropped(tmp_path):
    (tmp_path / "in").mkdir()
    pd.DataFrame({"item_id": ["T5-001"], "session_id": ["s1"], "turn_number": [4], "mode": ["recode"],
                  "units_now": ["1. Update the parser\n2. Run the tests"]}).to_csv(tmp_path / "in" / "T5_sample.csv", index=False)
    rows = reduce.reduce_samples(tmp_path / "in", tmp_path / "out")
    kept = pd.read_csv(tmp_path / "out" / "T5_sample.csv")
    assert "units_now" not in kept.columns and rows[0]["dropped_columns"] == "units_now"
