"""Tests for the coding-sample helpers."""

import importlib.util
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("tools", ROOT / "validation/02_build_coding_tools.py")
tools = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tools)


def test_scrub_removes_user_directories():
    assert tools.scrub("/Users/alex/proj/a.py") == "~/proj/a.py"
    assert tools.scrub("/home/sam/x") == "~/x"
    assert tools.scrub("C:\\Users\\kim\\y") == "~\\y"
    assert tools.scrub("src/a.py") == "src/a.py" and tools.scrub(None) == ""


def test_stratified_respects_sizes_and_shortfalls():
    d = pd.DataFrame({"k": [0] * 20 + [1] * 3})
    got = tools.stratified(d, "k", [5, 5], np.random.default_rng(1))
    assert (got.k == 0).sum() == 5 and (got.k == 1).sum() == 3


def test_overlap_is_spread_over_strata():
    d = pd.DataFrame({"k": [0] * 14 + [1] * 13 + [2] * 13})
    mask = tools.mark_overlap(d, "k", 12, np.random.default_rng(1))
    assert mask.sum() == 12 and d[mask].k.value_counts().tolist() == [4, 4, 4]


def test_minutes_grow_with_item_size():
    small = {"report": "x" * 100, "claims": [{}]}
    large = {"report": "x" * 5000, "claims": [{}] * 5}
    assert tools.minutes("T1", large) > tools.minutes("T1", small) > 0


def test_bad_unit_codes_parse_or_flag():
    assert tools._bad_units("1,2,3") == [1, 2, 3] and tools._bad_units(float("nan")) == [] and tools._bad_units("") == []
    assert tools._bad_units("y") is None


def test_t8_draw_is_disjoint_and_excludes_test_runs():
    import pandas as pd
    steps = pd.DataFrame({"session_id": [f"s{i:03d}" for i in range(120)],
                          "tests_label": ["asserts" if i % 2 else "silent" for i in range(120)]})
    j2 = pd.DataFrame({"session_id": [f"s{i:03d}" for i in range(120)], "j2_parsed": True,
                       "tests_run_answer": ["yes" if i % 3 else "no" for i in range(120)]})
    tested = {f"s{i:03d}" for i in range(0, 120, 7)}
    s = tools.draw_t8(steps, j2, tested, 20260910)
    assert (s.source == "pattern").sum() == 25 and (s.source == "j2").sum() == 25
    assert s.session_id.is_unique and not set(s.session_id) & tested
    pat = set(steps.session_id[steps.tests_label == "asserts"])
    assert set(s.session_id[s.source == "pattern"]) <= pat
    assert s.equals(tools.draw_t8(steps, j2, tested, 20260910))
