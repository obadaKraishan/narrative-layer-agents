"""Tests for segmentation and structured plan deduplication."""

import json
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.narrative import (  # noqa: E402
    normalise_text, payload_shape, segment, structured_plans_dedup, structured_plans_legacy,
)


def turns(rows):
    return pd.DataFrame(rows, columns=["session_id", "turn_number", "turn_type", "content"])


def test_thinking_after_last_tool_is_not_prospective_when_fixed():
    df = turns([("s", 0, "assistant_thinking", "first think"), ("s", 1, "tool_use", ""),
                ("s", 2, "assistant_thinking", "after"), ("s", 3, "assistant_response", "done now")])
    legacy = segment(df).set_index("turn_number").span_role
    fixed = segment(df, fix_thinking=True).set_index("turn_number").span_role
    assert legacy[2] == "prospective" and fixed[2] == "neither"
    assert fixed[0] == "prospective" and fixed[3] == "retrospective"


def calls(*payloads, tool="TodoWrite"):
    return pd.DataFrame([{"session_id": "s", "turn_number": i, "tool_name": tool,
                          "tool_input_json": json.dumps(p)} for i, p in enumerate(payloads)])


def test_todowrite_resend_counts_once():
    a = {"todos": [{"content": "Read the config", "status": "pending"}]}
    b = {"todos": [{"content": "Read the config", "status": "completed"}]}
    assert len(structured_plans_legacy(calls(a, b))) == 2
    out = structured_plans_dedup(calls(a, b))
    assert len(out) == 1 and out.turn_number.iloc[0] == 0
    assert out.n_appearances.iloc[0] == 2 and not out.revised.iloc[0]


def test_changed_text_at_same_position_is_a_revision():
    a = {"todos": [{"content": "Read the config"}, {"content": "Run tests"}]}
    b = {"todos": [{"content": "Read the settings file"}, {"content": "Run tests"}]}
    out = structured_plans_dedup(calls(a, b))
    assert len(out) == 3
    assert out.set_index("text").revised["Read the settings file"]
    assert not out.set_index("text").revised["Run tests"]


def test_new_item_is_not_a_revision():
    a = {"todos": [{"content": "One thing"}]}
    b = {"todos": [{"content": "One thing"}, {"content": "Second thing"}]}
    assert not structured_plans_dedup(calls(a, b)).revised.any()


def test_task_update_with_same_text_is_a_status_change():
    df = pd.concat([calls({"taskId": "1", "description": "Add the parser"}, tool="TaskCreate"),
                    calls({"taskId": "1", "status": "done", "description": "Add the parser"}, tool="TaskUpdate")]
                   ).assign(turn_number=[0, 1])
    assert len(structured_plans_legacy(df)) == 2
    assert len(structured_plans_dedup(df)) == 1


def test_task_update_with_new_text_under_known_id_is_a_revision():
    df = pd.concat([calls({"taskId": "1", "description": "Add the parser"}, tool="TaskCreate"),
                    calls({"taskId": "1", "description": "Add the lexer"}, tool="TaskUpdate")]
                   ).assign(turn_number=[0, 1])
    out = structured_plans_dedup(df)
    assert len(out) == 2 and out.revised.tolist() == [False, True]


def test_normalise_and_shape():
    assert normalise_text("  Run   Tests. ") == "run tests"
    shape = payload_shape({"todos": [{"content": "secret text", "status": "pending", "id": "1"}], "n": 3})
    assert shape == {"todos": [{"content": "<text 11 chars>", "status": "<status>", "id": "<id>"}], "n": "<number>"}
