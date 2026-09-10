#!/usr/bin/env python
"""Maps tool calls onto six canonical action types."""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.config import load_config                              # noqa: E402
from src.io_utils import run_manifest, save_csv, save_json, save_txt  # noqa: E402
from src.logging_utils import fmt_int, start_run                # noqa: E402
from src.paths import DATA_INTERIM, DATA_RAW, Outputs, rel      # noqa: E402

OUT = Outputs(__file__)

NEEDED = ["session_id", "turn_number", "turn_type", "role", "tool_name",
          "tool_call_id", "file_path", "command", "pattern", "category",
          "bash_category", "agent", "model", "repo_id", "content"]

# tool name (lowercased) -> canonical type. Order matters: first match wins.
TOOL_RULES: list[tuple[str, str]] = [
    (r"^(read|view|cat|open|notebookread)$", "read"),
    (r"^(glob|grep|search|find|ls|toolsearch|websearch|webfetch)$", "read"),
    (r"^(write|create|notebookedit)$", "write"),
    (r"^(edit|multiedit|str_replace|patch|apply_patch|update)$", "write"),
    (r"^(bash|shell|run|execute|terminal|command)$", "execute"),
    (r"^(task|agent|taskcreate|taskupdate|todowrite|todoread|plan)$", "orchestrate"),
    (r"^(fetch|http|curl|request|browser|navigate)$", "network"),
]
DESTRUCTIVE_CMD = re.compile(
    r"\b(rm\s+-[rf]|rmdir|git\s+(reset\s+--hard|clean\s+-[fdx]|push\s+--force|"
    r"push\s+-f)|drop\s+(table|database)|truncate|dd\s+if=|mkfs|shutdown|"
    r"kill\s+-9|npm\s+publish|docker\s+rmi?)\b", re.I)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=str(DATA_RAW / "swechat"),
                    help="directory holding conversations.parquet")
    ap.add_argument("--sample", type=int, default=None,
                    help="limit to N sessions (debugging)")
    ap.add_argument("--seed", type=int, default=None)
    return ap.parse_args()


def classify(tool: str | None) -> str:
    t = (tool or "").strip().lower()
    if not t:
        return "unknown"
    for pat, kind in TOOL_RULES:
        if re.match(pat, t):
            return kind
    # substring fallback so the long tail of tool names is not lost
    for frag, kind in (("read", "read"), ("search", "read"), ("list", "read"),
                       ("write", "write"), ("edit", "write"), ("create", "write"),
                       ("bash", "execute"), ("exec", "execute"), ("run", "execute"),
                       ("fetch", "network"), ("http", "network"),
                       ("task", "orchestrate"), ("todo", "orchestrate")):
        if frag in t:
            return kind
    return "other"


def is_irreversible(row) -> bool:
    cmd = row.get("command") or ""
    if cmd and DESTRUCTIVE_CMD.search(str(cmd)):
        return True
    return False


def canonicalize(df: pd.DataFrame, run) -> pd.DataFrame:
    tools = df[df.turn_type == "tool_use"].copy()
    tools["action_type"] = tools.tool_name.map(classify)
    tools["irreversible"] = tools.apply(is_irreversible, axis=1)
    tools["target"] = tools.file_path.fillna(tools.command).fillna(tools.pattern)
    tools["action_index"] = tools.groupby("session_id").cumcount()
    cols = ["session_id", "turn_number", "action_index", "tool_name", "action_type",
            "irreversible", "target", "command", "file_path", "category",
            "bash_category", "agent", "model", "repo_id", "tool_call_id"]
    return tools[[c for c in cols if c in tools.columns]].reset_index(drop=True)


def build_txt(actions: pd.DataFrame, dist: pd.DataFrame, unmapped: pd.DataFrame,
              n_sessions: int, n_turns: int) -> str:
    W = 78
    L = ["=" * W, "  CANONICALIZATION REPORT",
         "  narrative-layer-agents \u2014 the ground truth every score is measured against",
         "=" * W, ""]
    L += ["-" * W, "SAMPLE", "-" * W,
          f"  sessions              {n_sessions:,}",
          f"  turns read            {n_turns:,}",
          f"  tool_use turns        {len(actions):,}",
          f"  actions per session   mean {actions.groupby('session_id').size().mean():.1f}, "
          f"median {actions.groupby('session_id').size().median():.0f}", ""]

    L += ["-" * W, "ACTION TYPE DISTRIBUTION", "-" * W]
    for _, r in dist.iterrows():
        L.append(f"  {r['action_type']:<14} {fmt_int(r['n']):>9}  {r['pct']:5.1f}%")
    L.append("")
    irr = int(actions.irreversible.sum())
    L.append(f"  irreversible actions  {fmt_int(irr)}  "
             f"({100 * irr / max(len(actions), 1):.2f}% of all actions)")
    L.append("  Irreversibility is the RQ2 moderator: does self-report fidelity")
    L.append("  degrade precisely where an error cannot be undone?")
    L.append("")

    if len(unmapped):
        L += ["-" * W, "UNMAPPED TOOL NAMES", "-" * W,
              "  These fell through to 'other'. If any is frequent, add a rule to",
              "  TOOL_RULES rather than letting it blur the action taxonomy.", ""]
        for _, r in unmapped.head(15).iterrows():
            L.append(f"  {fmt_int(r['n']):>8}  {r['tool_name']}")
        L.append("")

    L += ["-" * W, "NEXT STEP", "-" * W,
          "  python data_processing/02_extract_narrative_units.py", "", "=" * W]
    return "\n".join(L)


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    src = pathlib.Path(args.input) / "conversations.parquet"

    run.config_block({"input": rel(src), "sample": args.sample or "all sessions",
                      "seed": args.seed or cfg.run.seed})
    if not src.exists():
        run.fail(f"{rel(src)} not found",
                 "python data_collection/01_fetch_primary_corpora.py")

    with run.step("reading conversations", total=4) as st:
        import pyarrow.parquet as pq
        available = set(pq.ParquetFile(src).schema.names)
        cols = [c for c in NEEDED if c in available]
        missing = [c for c in NEEDED if c not in available]
        if missing:
            run.warn(f"columns absent from the corpus: {', '.join(missing)}")
        df = pd.read_parquet(src, columns=cols)
        if args.sample:
            keep = (pd.Series(sorted(df.session_id.unique()))
                    .sample(min(args.sample, df.session_id.nunique()),
                            random_state=args.seed or cfg.run.seed))
            df = df[df.session_id.isin(set(keep))]
        st.detail(f"{fmt_int(len(df))} turns, {fmt_int(df.session_id.nunique())} sessions")

    with run.step("canonicalizing tool calls") as st:
        actions = canonicalize(df, run)
        st.detail(f"{fmt_int(len(actions))} actions")

    with run.step("summarising") as st:
        dist = (actions.action_type.value_counts()
                .rename_axis("action_type").reset_index(name="n"))
        dist["pct"] = 100 * dist.n / max(len(actions), 1)
        unmapped = (actions[actions.action_type.isin(["other", "unknown"])]
                    .tool_name.value_counts().rename_axis("tool_name")
                    .reset_index(name="n"))
        st.detail(f"{len(dist)} types, {len(unmapped)} unmapped names")
        if len(unmapped) and unmapped.n.iloc[0] > len(actions) * 0.02:
            run.warn(f"'{unmapped.tool_name.iloc[0]}' is {100*unmapped.n.iloc[0]/len(actions):.1f}% "
                     "of actions but unmapped. Add a rule to TOOL_RULES.")

    with run.step("writing outputs") as st:
        DATA_INTERIM.mkdir(parents=True, exist_ok=True)
        ap = DATA_INTERIM / "actions.parquet"
        actions.to_parquet(ap, index=False)
        run.wrote(ap, rows=len(actions))
        save_csv(dist, OUT.csv("action_type_distribution.csv"), run)
        if len(unmapped):
            save_csv(unmapped, OUT.csv("unmapped_tools.csv"), run)
        man = run_manifest(run, cfg, inputs=[src])
        save_json({"n_sessions": int(df.session_id.nunique()),
                   "n_turns": int(len(df)), "n_actions": int(len(actions)),
                   "distribution": dist.to_dict("records"),
                   "irreversible": int(actions.irreversible.sum())},
                  OUT.json("canonicalization_stats.json"), run, manifest=man)
        save_txt(build_txt(actions, dist, unmapped, df.session_id.nunique(), len(df)),
                 OUT.txt("canonicalization_report.txt"), run)
        st.detail("parquet + csv + json + txt")

    run.summary({
        "sessions": int(df.session_id.nunique()),
        "actions": len(actions),
        "action types": len(dist),
        "irreversible": int(actions.irreversible.sum()),
        "unmapped tool names": len(unmapped),
    })
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
