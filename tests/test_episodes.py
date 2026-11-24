"""Tests for episode grouping."""

import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.episodes import primary_episodes, secondary_episodes, top_level_dirs  # noqa: E402


def test_primary_splits_on_responses_and_user_turns_only():
    types = ["user_prompt", "tool_use", "tool_result", "assistant_thinking", "tool_use", "assistant_response",
             "tool_use", "tool_result", "user_prompt", "tool_use"]
    df = pd.DataFrame({"session_id": ["s"] * len(types), "turn_number": range(len(types)), "turn_type": types})
    out = primary_episodes(df)
    assert out.index.tolist() == [1, 4, 6, 9]
    assert out.tolist() == [0, 0, 1, 2]


def test_primary_restarts_per_session():
    df = pd.DataFrame({"session_id": ["a", "a", "b"], "turn_number": [0, 1, 0],
                       "turn_type": ["tool_use", "assistant_response", "tool_use"]})
    assert primary_episodes(df).tolist() == [0, 0]


def test_primary_follows_record_order_and_keeps_shared_turn_numbers():
    df = pd.DataFrame({"session_id": ["s"] * 5, "turn_number": [3, 3, 5, 4, 6],
                       "turn_type": ["tool_use", "tool_use", "assistant_response", "tool_use", "tool_use"]})
    out = primary_episodes(df)
    assert out.index.tolist() == [0, 1, 3, 4]
    assert out.tolist() == [0, 0, 1, 1]


def test_top_level_dirs_strip_the_common_prefix():
    tops = top_level_dirs(["/repo/src/a.py", "/repo/src/b.py", "/repo/tests/c.py", None])
    assert tops == ["src", "src", "tests", ""]


def test_secondary_breaks_on_type_or_directory():
    df = pd.DataFrame({"session_id": ["s"] * 4, "action_index": range(4),
                       "coarse_shell": ["read", "read", "read", "write"],
                       "file_path": ["/r/src/a.py", "/r/src/b.py", "/r/tests/c.py", "/r/tests/d.py"]})
    assert secondary_episodes(df).tolist() == [0, 0, 1, 2]
