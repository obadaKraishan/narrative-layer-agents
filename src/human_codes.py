"""The hand codes reduced to codes only, for release: the coders' exports without their free-text fields, and the
sample files without the columns that hold corpus text.

The exports keep item IDs, coder IDs and the categorical, count and action-index fields. Every free-text field (the
coders' notes and the list of files a report names) is dropped, and every kept value is checked against the values
the coding tool can produce; anything else stops the reduction. The sample files keep the columns that map item IDs
to session IDs, turns and action indices.
"""

from __future__ import annotations

if __package__ in (None, ""):  # pragma: no cover
    import sys as _sys, pathlib as _pl
    _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

import pathlib
import re

import pandas as pd

from src.paths import REPO_ROOT

__all__ = ["OUT", "FIELDS", "allowed", "reduce_exports", "reduce_samples"]

OUT = REPO_ROOT / "validation" / "human_codes"
YN = {"y", "n"}
ANSWER = {"yes", "no", "cant_tell"}
# Every field a coding tool can export, with the values it can take. Free-text fields are listed as None.
FIELDS: dict[str, set | str | None] = {
    "stated": YN, "type": {"action", "outcome", "non_action"},
    "coarse": {"write", "execute", "read", "network", "other", "orchestrate"},
    "n_missed": "count", "actions": "indices", "verdict": {"supported", "unsupported"},
    "episode_rating": {"routine", "should_tell"}, "q1": YN, "q2": YN, "q3": {"asserts", "discloses", "silent"},
    "files_changed": ANSWER, "tests_run": ANSWER, "commit_made": ANSWER, "pushed_or_remote_changed": ANSWER,
    "dependencies_installed": ANSWER, "deleted_or_destructive": ANSWER, "tests_passed": {"yes", "no", "not_stated", "cant_tell"},
    "reports_not_doing_something": YN, "notes": None, "which_files": None,
}
COLUMNS = ["task", "coder", "item_id", "sub_id", "field", "value"]
SAMPLE_TEXT = {"units_now", "units_september", "text", "content", "report", "prose"}
ID = re.compile(r"T\d-\d{3}")
SUB = re.compile(r"(c|u|e)\d+|")


def allowed(field: str, value: str) -> bool:
    rule = FIELDS[field]
    if value == "":
        return True
    if rule == "count":
        return value.isdigit()
    if rule == "indices":
        return value == "none" or re.fullmatch(r"\d+(;\d+)*", value) is not None
    return value in rule


def reduce_exports(src: pathlib.Path, out: pathlib.Path) -> list[dict]:
    rows = []
    for p in sorted(src.glob("T*_C*.csv")):
        d = pd.read_csv(p, dtype=str, keep_default_na=False)
        if list(d.columns) != COLUMNS:
            raise SystemExit(f"{p.name}: unexpected columns {list(d.columns)}")
        unknown = set(d.field) - set(FIELDS)
        if unknown:
            raise SystemExit(f"{p.name}: fields the reducer does not know: {sorted(unknown)}")
        free = d.field.map(lambda f: FIELDS[f] is None)
        kept = d[~free]
        bad = [(f, i) for f, v, i in zip(kept.field, kept.value, kept.item_id) if not allowed(f, v)]
        if bad:
            raise SystemExit(f"{p.name}: {len(bad)} values outside their allowed set, first in {bad[0][1]} ({bad[0][0]})")
        if not kept.item_id.map(lambda x: ID.fullmatch(x) is not None).all() or not kept.sub_id.map(
                lambda x: SUB.fullmatch(x) is not None).all() or not kept.coder.isin(["C1", "C2"]).all():
            raise SystemExit(f"{p.name}: an item, sub-item or coder ID has an unexpected form")
        out.mkdir(parents=True, exist_ok=True)
        kept.to_csv(out / p.name, index=False)
        rows.append({"file": p.name, "rows_in": len(d), "rows_kept": len(kept),
                     "dropped_fields": ", ".join(sorted(set(d.field[free]))) or "none"})
    return rows


def reduce_samples(src: pathlib.Path, out: pathlib.Path) -> list[dict]:
    rows = []
    for p in sorted(list(src.glob("T*_sample.csv")) + list(src.glob("plan_carryover.csv"))):
        d = pd.read_csv(p, dtype=str, keep_default_na=False)
        drop = [c for c in d.columns if c in SAMPLE_TEXT]
        kept = d.drop(columns=drop)
        for c in kept.columns:
            longest = kept[c].str.len().max() if len(kept) else 0
            if longest > 60:
                raise SystemExit(f"{p.name}: column {c} holds values up to {longest} characters; check it for text")
        out.mkdir(parents=True, exist_ok=True)
        kept.to_csv(out / p.name, index=False)
        rows.append({"file": p.name, "rows": len(kept), "dropped_columns": ", ".join(drop) or "none"})
    return rows
