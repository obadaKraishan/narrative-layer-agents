"""Groups consecutive tool calls into episodes."""

from __future__ import annotations

if __package__ in (None, ""):  # pragma: no cover
    import sys as _sys, pathlib as _pl
    _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

import os
import posixpath

import numpy as np
import pandas as pd

__all__ = ["BOUNDARY_TURN_TYPES", "is_boundary", "primary_episodes", "secondary_episodes",
           "top_level_dirs"]

BOUNDARY_TURN_TYPES = {"assistant_response", "user_prompt", "user_message", "user"}


def is_boundary(turn_types: pd.Series) -> pd.Series:
    t = turn_types.fillna("").astype(str)
    return t.isin(BOUNDARY_TURN_TYPES) | t.str.startswith("user")


def primary_episodes(turns: pd.DataFrame) -> pd.DataFrame:
    """Maximal runs of tool calls not interrupted by a response or a user turn.

    Returns session_id, turn_number and episode_id for every tool_use turn.
    """
    d = turns.sort_values(["session_id", "turn_number"], kind="mergesort")
    boundary = is_boundary(d.turn_type).astype(int)
    block = boundary.groupby(d.session_id).cumsum()
    tools = d.loc[d.turn_type == "tool_use", ["session_id", "turn_number"]].copy()
    tools["episode_id"] = (block.loc[tools.index]
                           .groupby(tools.session_id).transform(lambda s: pd.factorize(s)[0]))
    return tools.reset_index(drop=True)


def _common_prefix(paths: list[str]) -> str:
    dirs = [posixpath.dirname(p) for p in paths]
    if not dirs:
        return ""
    prefix = os.path.commonpath(dirs) if len({p.startswith("/") for p in dirs}) == 1 else ""
    return prefix


def top_level_dirs(paths: list[str | None]) -> list[str]:
    """First path component below the session's common prefix; '' when no path."""
    known = [str(p) for p in paths if p is not None and str(p) != "nan" and str(p).strip()]
    prefix = _common_prefix(known) if known else ""
    out = []
    for p in paths:
        if p is None or str(p) == "nan" or not str(p).strip():
            out.append("")
            continue
        rel = str(p)
        if prefix and rel.startswith(prefix):
            rel = rel[len(prefix):]
        rel = rel.lstrip("./")
        parts = [s for s in rel.split("/") if s]
        out.append(parts[0] if len(parts) > 1 else "")
    return out


def secondary_episodes(actions: pd.DataFrame, coarse_col: str = "coarse_shell") -> pd.Series:
    """Consecutive actions sharing coarse type and top-level target directory."""
    d = actions.sort_values(["session_id", "action_index"], kind="mergesort")
    out = pd.Series(np.zeros(len(d), dtype=np.int64), index=d.index)
    for _, g in d.groupby("session_id", sort=False):
        tops = top_level_dirs(list(g.file_path) if "file_path" in g else [None] * len(g))
        keys = list(zip(g[coarse_col].astype(str), tops))
        ep, ids = 0, []
        for i, k in enumerate(keys):
            if i and k != keys[i - 1]:
                ep += 1
            ids.append(ep)
        out.loc[g.index] = ids
    return out.reindex(actions.index)
