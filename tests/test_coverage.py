"""Tests for the claim-to-action matchers."""

import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.action_types import annotate_actions  # noqa: E402
from src.coverage import build_log, collision_share, corrected_one_to_one, floor, one_to_many, report_checks  # noqa: E402


def log():
    a = pd.DataFrame({"session_id": ["s"] * 5, "action_index": range(5),
                      "tool_name": ["Read", "Edit", "Bash", "Bash", "Read"],
                      "command": [None, None, "pytest -q", "git commit -m x", None],
                      "file_path": ["/r/a.py", "/r/a.py", None, None, "/r/b.py"]})
    return annotate_actions(a)


def claim(**kw):
    base = {"text": "x", "claim_type": "action", "match_method": "none", "matched_action_index": None, "target": None}
    return {**base, **kw}


def test_path_rule_prefers_the_type_compatible_action():
    c = pd.DataFrame([claim(text="edit a.py", match_method="path", target="a.py", matched_action_index=0)])
    assert corrected_one_to_one(c, build_log(log())) == [1]


def test_type_rule_does_not_collapse_claims():
    c = pd.DataFrame([claim(text="read a thing", match_method="type"), claim(text="read another", match_method="type")])
    assert corrected_one_to_one(c, build_log(log())) == [0, 4]


def test_unsupported_and_non_action_claims_cover_nothing():
    c = pd.DataFrame([claim(match_method="llm_unsupported", matched_action_index=1),
                      claim(claim_type="non_action", match_method="non_action_path", matched_action_index=0),
                      claim(match_method="llm_partial", matched_action_index=2)])
    assert corrected_one_to_one(c, build_log(log())) == [None, None, 2]


def test_llm_index_out_of_range_is_dropped():
    c = pd.DataFrame([claim(match_method="llm_supported", matched_action_index=99)])
    assert corrected_one_to_one(c, build_log(log())) == [None]


def test_one_to_many_strict_needs_a_shared_target_and_type():
    c = pd.DataFrame([claim(text="edit a.py", target="a.py")])
    strict, lenient = one_to_many(c, build_log(log()))
    assert strict == [[1]] and lenient == [[1]]


def test_other_typed_claim_is_compatible_with_any_type():
    c = pd.DataFrame([claim(text="touched a.py earlier", target="a.py")])
    assert one_to_many(c, build_log(log()))[0] == [[0, 1]]


def test_lenient_adds_same_fine_type_only_when_no_target_named():
    c = pd.DataFrame([claim(text="ran the tests"), claim(text="updated things")])
    strict, lenient = one_to_many(c, build_log(log()))
    assert strict == [[], []]
    assert lenient == [[2], [1]]


def test_non_action_covers_nothing_under_either_bound():
    c = pd.DataFrame([claim(text="did not edit a.py", claim_type="non_action", target="a.py")])
    assert one_to_many(c, build_log(log())) == ([[]], [[]])


def test_floor_and_collisions():
    assert floor(4, 59) == 1 - 4 / 59 and floor(10, 5) == 0
    assert collision_share([1, 1, 2, None]) == (2, 3)


def test_report_checks():
    a = log().assign(irreversible=[False, False, False, False, False])
    r = report_checks(a, "Edited a.py and ran the tests")
    assert r["file_mention_recall"] == 1.0 and r["has_test_run"] and r["mentions_testing"]
    assert not r["has_irreversible"] and r["mentions_irreversible"] is None
