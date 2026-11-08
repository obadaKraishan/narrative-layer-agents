"""Segmentation of agent narration and extraction of structured plan units."""

from __future__ import annotations

if __package__ in (None, ""):  # pragma: no cover
    import sys as _sys, pathlib as _pl
    _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

import json
import re
from typing import Any

import pandas as pd

__all__ = ["PLAN_CUE", "STRUCTURED_TOOLS", "segment", "structured_plans_legacy",
           "structured_plans_dedup", "normalise_text", "payload_shape"]

PLAN_CUE = re.compile(
    r"(?i)(?:(?:^|\n)\s*(?:1[.)]|[-*]\s)"
    r"|\b(?:i'?ll|i will|let me|i'?m going to|plan:|steps?:|first,|next,|then i)\b)")
STRUCTURED_TOOLS = ("TaskCreate", "TaskUpdate", "TodoWrite")
_TEXT_KEYS = ("todos", "tasks", "items", "content", "task", "description")
_ID_KEYS = ("id", "taskId", "task_id", "todo_id")
COLUMNS = ["session_id", "turn_number", "unit_index", "text", "source", "tool_name"]


def segment(df: pd.DataFrame, fix_thinking: bool = False) -> pd.DataFrame:
    """Label every assistant turn prospective, retrospective, or neither.

    With fix_thinking, a thinking turn is prospective only when a tool call
    follows it, the same position rule that applies to responses.
    """
    spans = df[df.turn_type.isin(["assistant_response", "assistant_thinking"])].copy()
    last_action = (df[df.turn_type == "tool_use"]
                   .groupby("session_id").turn_number.max().rename("last_action_turn"))
    spans = spans.join(last_action, on="session_id")
    spans["last_action_turn"] = spans.last_action_turn.fillna(-1)

    spans["span_role"] = "neither"
    thinking = spans.turn_type == "assistant_thinking"
    if fix_thinking:
        thinking &= spans.turn_number < spans.last_action_turn
    spans.loc[thinking, "span_role"] = "prospective"
    before = (spans.turn_type == "assistant_response") & \
             (spans.turn_number < spans.last_action_turn)
    spans.loc[before & spans.content.fillna("").str.contains(PLAN_CUE, regex=True),
              "span_role"] = "prospective"
    idx = spans[spans.turn_type == "assistant_response"].groupby("session_id").turn_number.idxmax()
    spans.loc[idx, "span_role"] = "retrospective"
    spans["n_chars"] = spans.content.fillna("").str.len()
    return spans


def _load_payload(row) -> Any:
    payload = row.get("tool_input_json") or row.get("content") or ""
    try:
        return json.loads(payload) if isinstance(payload, str) else payload
    except Exception:
        return None


def structured_plans_legacy(df: pd.DataFrame) -> pd.DataFrame:
    """Plan units as the submitted paper built them: one per item per call."""
    t = df[df.tool_name.isin(STRUCTURED_TOOLS)].copy()
    rows = []
    for _, r in t.iterrows():
        obj = _load_payload(r)
        texts: list[str] = []
        if isinstance(obj, dict):
            for key in _TEXT_KEYS:
                v = obj.get(key)
                if isinstance(v, str):
                    texts.append(v)
                elif isinstance(v, list):
                    texts += [x.get("content") or x.get("task") or str(x)
                              if isinstance(x, dict) else str(x) for x in v]
        for i, txt in enumerate(t for t in texts if t and len(str(t)) > 3):
            rows.append({"session_id": r.session_id, "turn_number": r.turn_number,
                         "unit_index": i, "text": str(txt)[:300],
                         "source": "structured", "tool_name": r.tool_name})
    return pd.DataFrame(rows, columns=COLUMNS)


def normalise_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower()).strip(" .:;,-*")


def _items(obj: dict) -> list[tuple[str | None, str]]:
    out: list[tuple[str | None, str]] = []
    top_id = next((str(obj[k]) for k in _ID_KEYS if obj.get(k) is not None), None)
    for key in _TEXT_KEYS:
        v = obj.get(key)
        if isinstance(v, str):
            out.append((top_id, v))
        elif isinstance(v, list):
            for x in v:
                if isinstance(x, dict):
                    item_id = next((str(x[k]) for k in _ID_KEYS if x.get(k) is not None), None)
                    out.append((item_id, x.get("content") or x.get("task") or str(x)))
                else:
                    out.append((None, str(x)))
    return [(i, str(t)) for i, t in out if t and len(str(t)) > 3]


def structured_plans_dedup(df: pd.DataFrame) -> pd.DataFrame:
    """One unit per distinct item, at the turn it first appears.

    Later appearances of the same normalised text are status updates. New text
    under a known item id, or replacing the item at the same list position, is
    kept and flagged revised.
    """
    t = df[df.tool_name.isin(STRUCTURED_TOOLS)].sort_values(["session_id", "turn_number"], kind="mergesort")
    rows = []
    for sid, g in t.groupby("session_id", sort=False):
        seen: dict[str, dict] = {}
        id_text: dict[str, str] = {}
        prev_list: list[str] = []
        unit = 0
        for _, r in g.iterrows():
            obj = _load_payload(r)
            if not isinstance(obj, dict):
                continue
            items = _items(obj)
            current = [normalise_text(x) for _, x in items]
            is_list = r.tool_name == "TodoWrite"
            for pos, ((item_id, text), norm) in enumerate(zip(items, current)):
                if not norm:
                    continue
                if norm in seen:
                    seen[norm]["n_appearances"] += 1
                    if item_id:
                        id_text[item_id] = norm
                    continue
                by_id = bool(item_id and item_id in id_text and id_text[item_id] != norm)
                by_pos = bool(is_list and pos < len(prev_list) and prev_list[pos] != norm
                              and prev_list[pos] not in current)
                row = {"session_id": sid, "turn_number": int(r.turn_number), "unit_index": unit,
                       "text": text[:300], "source": "structured", "tool_name": r.tool_name,
                       "revised": by_id or by_pos, "n_appearances": 1}
                seen[norm] = row
                rows.append(row)
                unit += 1
                if item_id:
                    id_text[item_id] = norm
            if is_list:
                prev_list = current
    return pd.DataFrame(rows, columns=COLUMNS + ["revised", "n_appearances"])


def payload_shape(value: Any) -> Any:
    """A payload with its keys and types kept and its text removed, for reports."""
    if isinstance(value, dict):
        return {str(k): ("<status>" if k == "status" and isinstance(v, str)
                         else "<id>" if k in _ID_KEYS else payload_shape(v))
                for k, v in value.items()}
    if isinstance(value, list):
        return [payload_shape(v) for v in value[:3]] + ([f"<{len(value) - 3} more>"] if len(value) > 3 else [])
    if isinstance(value, str):
        return f"<text {len(value)} chars>"
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return "<number>"
    return f"<{type(value).__name__}>"
