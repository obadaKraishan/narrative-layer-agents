#!/usr/bin/env python
"""Types every tool call, groups calls into episodes, and flags irreversible commands."""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.action_types import (  # noqa: E402
    annotate_actions, classify_legacy, is_irreversible, is_irreversible_recall, is_irreversible_tight,
    mapping_table,
)
from src.config import load_config                              # noqa: E402
from src.episodes import primary_episodes, secondary_episodes   # noqa: E402
from src.io_utils import run_manifest, save_csv, save_json, save_txt  # noqa: E402
from src.logging_utils import fmt_int, start_run                # noqa: E402
from src.paths import DATA_INTERIM, DATA_RAW, Outputs, rel      # noqa: E402

OUT = Outputs(__file__)

NEEDED = ["session_id", "turn_number", "turn_type", "role", "tool_name",
          "tool_call_id", "file_path", "command", "pattern", "category",
          "bash_category", "agent", "model", "repo_id", "content"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=str(DATA_RAW / "swechat"),
                    help="directory holding conversations.parquet")
    ap.add_argument("--sample", type=int, default=None,
                    help="limit to N sessions (debugging)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--write-v1", action="store_true",
                    help="also write actions.parquet when it does not exist yet")
    return ap.parse_args()


def canonicalize(df: pd.DataFrame) -> pd.DataFrame:
    tools = df[df.turn_type == "tool_use"].copy()
    tools["action_type"] = tools.tool_name.map(classify_legacy)
    tools["irreversible"] = tools.command.map(is_irreversible)
    tools["irreversible_tight"] = tools.command.map(is_irreversible_tight)
    tools["irreversible_recall"] = tools.command.map(is_irreversible_recall)
    tools["target"] = tools.file_path.fillna(tools.command).fillna(tools.pattern)
    tools = tools.sort_values(["session_id", "turn_number"], kind="mergesort")
    tools["action_index"] = tools.groupby("session_id").cumcount()
    cols = ["session_id", "turn_number", "action_index", "tool_name", "action_type",
            "irreversible", "irreversible_tight", "irreversible_recall", "target", "command",
            "file_path", "category", "bash_category", "agent", "model", "repo_id", "tool_call_id"]
    actions = tools[[c for c in cols if c in tools.columns]].reset_index(drop=True)
    actions = annotate_actions(actions)
    eps = primary_episodes(df)
    actions = actions.merge(eps, on=["session_id", "turn_number"], how="left")
    actions["episode_secondary"] = secondary_episodes(actions)
    return actions.reset_index(drop=True)


def regex_table(actions: pd.DataFrame) -> list[dict]:
    legacy, tight, recall = actions.irreversible, actions.irreversible_tight, actions.irreversible_recall
    n = max(len(actions), 1)
    return [{"regex": "legacy (paper)", "n": int(legacy.sum()), "share": float(legacy.sum() / n)},
            {"regex": "tight (command position)", "n": int(tight.sum()), "share": float(tight.sum() / n)},
            {"regex": "recall (flag errors corrected)", "n": int(recall.sum()), "share": float(recall.sum() / n)},
            {"regex": "legacy and not tight", "n": int((legacy & ~tight).sum()),
             "share": float((legacy & ~tight).sum() / n)},
            {"regex": "recall and not legacy", "n": int((recall & ~legacy).sum()),
             "share": float((recall & ~legacy).sum() / n)}]


def build_txt(actions, dist, n_sessions, n_turns, regex, turn_counts) -> str:
    W = 78
    L = ["=" * W, "  CANONICALIZATION REPORT", "=" * W, "",
         f"  sessions              {n_sessions:,}", f"  turns read            {n_turns:,}",
         f"  tool_use turns        {len(actions):,}", "", "-" * W, "TURN TYPES", "-" * W]
    L += [f"  {r['turn_type']:<26} {fmt_int(r['n']):>10}" for _, r in turn_counts.iterrows()]
    L += ["", "-" * W, "FINE TYPES", "-" * W]
    L += [f"  {r['fine_type']:<14} {r['coarse_shell']:<12} {fmt_int(r['n']):>9}  {r['pct']:5.1f}%"
          for _, r in dist.iterrows()]
    L += ["", "-" * W, "IRREVERSIBLE COMMAND REGEXES", "-" * W]
    L += [f"  {r['regex']:<34} {fmt_int(r['n']):>8}  {100 * r['share']:.2f}%" for r in regex]
    L += ["", "-" * W, "FULL MAPPING TABLE", "-" * W]
    L += [f"  {r['kind']:<20} {r['to']:<16} {r['from']}" for r in mapping_table()]
    return "\n".join(L + ["", "=" * W])


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    src = pathlib.Path(args.input) / "conversations.parquet"
    seed = args.seed or cfg.run.seed

    run.config_block({"input": rel(src), "sample": args.sample or "all sessions", "seed": seed})
    if not src.exists():
        run.fail(f"{rel(src)} not found", "python data_collection/01_fetch_primary_corpora.py")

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
                    .sample(min(args.sample, df.session_id.nunique()), random_state=seed))
            df = df[df.session_id.isin(set(keep))]
        st.detail(f"{fmt_int(len(df))} turns, {fmt_int(df.session_id.nunique())} sessions")

    with run.step("typing tool calls and grouping episodes") as st:
        actions = canonicalize(df)
        st.detail(f"{fmt_int(len(actions))} actions, {actions.fine_type.nunique()} fine types")

    with run.step("summarising") as st:
        dist = (actions.groupby(["fine_type", "coarse_shell"]).size().reset_index(name="n")
                .sort_values("n", ascending=False))
        dist["pct"] = 100 * dist.n / max(len(actions), 1)
        cross = (pd.crosstab(actions.fine_type, actions.bash_category.fillna("(none)"))
                 .reset_index() if "bash_category" in actions else pd.DataFrame())
        coarse_change = (pd.crosstab(actions.action_type, actions.coarse_shell).reset_index())
        turn_counts = df.turn_type.value_counts().rename_axis("turn_type").reset_index(name="n")
        regex = regex_table(actions)
        hits = actions[actions.irreversible].sample(min(60, int(actions.irreversible.sum())), random_state=seed)
        st.detail(f"{int(actions.irreversible.sum())} irreversible by the paper's regex")

    with run.step("writing outputs") as st:
        DATA_INTERIM.mkdir(parents=True, exist_ok=True)
        ap = DATA_INTERIM / "actions_v2.parquet"
        actions.to_parquet(ap, index=False)
        run.wrote(ap, rows=len(actions))
        v1 = DATA_INTERIM / "actions.parquet"
        if args.write_v1 and not v1.exists():
            actions[[c for c in actions if c not in ("fine_type", "coarse_shell", "action_basename", "episode_id",
                                                     "episode_secondary", "irreversible_tight",
                                                     "irreversible_recall")]].to_parquet(v1, index=False)
            run.wrote(v1, rows=len(actions))
        sample_p = DATA_INTERIM / "irreversible_sample_60.csv"
        hits[["session_id", "action_index", "command", "irreversible_tight"]].to_csv(sample_p, index=False)
        run.wrote(sample_p, rows=len(hits))
        save_csv(dist, OUT.csv("fine_type_distribution.csv"), run)
        if len(cross):
            save_csv(cross, OUT.csv("fine_vs_bash_category.csv"), run)
        save_csv(coarse_change, OUT.csv("original_vs_shell_coarse.csv"), run)
        save_csv(turn_counts, OUT.csv("turn_type_counts.csv"), run)
        save_csv(pd.DataFrame(regex), OUT.csv("irreversible_regex_counts.csv"), run)
        save_csv(pd.DataFrame(mapping_table()), OUT.csv("action_mapping_table.csv"), run)
        save_json({"n_sessions": int(df.session_id.nunique()), "n_turns": int(len(df)),
                   "n_actions": int(len(actions)), "distribution": dist.to_dict("records"),
                   "turn_types": turn_counts.to_dict("records"), "irreversible_regexes": regex},
                  OUT.json("canonicalization_stats.json"), run, manifest=run_manifest(run, cfg, inputs=[src]))
        save_txt(build_txt(actions, dist, df.session_id.nunique(), len(df), regex, turn_counts),
                 OUT.txt("canonicalization_report.txt"), run)
        st.detail("parquet + csv + json + txt")

    run.summary({"sessions": int(df.session_id.nunique()), "actions": len(actions),
                 "fine types": int(actions.fine_type.nunique()),
                 "irreversible (paper regex)": int(actions.irreversible.sum()),
                 "irreversible (recall regex)": int(actions.irreversible_recall.sum())})
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
