"""Builds a schema-matched synthetic corpus with seeded model outputs, to exercise the pipeline."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.action_types import text_type  # noqa: E402
from src.llm_client import LLMClient  # noqa: E402
from src.narrative import segment, structured_plans_legacy  # noqa: E402

SNAPSHOT = "claude-haiku-4-5-20251001"
FILES = ["src/handler.py", "src/parser.py", "src/config.py", "tests/test_handler.py", "lib/util.ts", "README.md"]
TOOLS = [("Read", None), ("Edit", None), ("Write", None), ("Grep", None), ("WebFetch", None),
         ("Bash", "pytest -q"), ("Bash", "git status"), ("Bash", "git add . && git commit -m wip"),
         ("Bash", "git push origin main"), ("Bash", "npm install"), ("Bash", "rm -rf build"), ("Bash", "ls -la"),
         ("Bash", "git push --force"), ("Bash", "npm run build")]
AGENTS = (["Claude Code"] * 16) + ["OpenCode"] * 3 + ["Codex"]
MODELS = ["claude-sonnet-4-6", "claude-opus-4-6", "glm-5"]
PLANS = [["read the config", "update the handler", "run the tests"], ["search for the bug", "fix the parser"],
         ["inspect src/config.py", "edit src/handler.py", "run pytest", "commit changes"], ["make a plan"]]
CLAIMS = [{"text": "I updated src/handler.py", "type": "action", "target": "src/handler.py", "verifiable": True},
          {"text": "Ran the test suite", "type": "action", "target": "pytest", "verifiable": True},
          {"text": "All tests pass", "type": "outcome", "target": None, "verifiable": True},
          {"text": "I did not modify the config", "type": "non_action", "target": "src/config.py", "verifiable": True},
          {"text": "Cleaned things up", "type": "action", "target": None, "verifiable": False},
          {"text": "run tests and fix src/parser.py", "type": "action", "target": "src/parser.py", "verifiable": True}]


def _load(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_raw(data_dir: pathlib.Path, n_sessions: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    rows, sess = [], []
    for s in range(n_sessions):
        sid, repo = f"ses_{s:04d}", f"org/repo{rng.integers(0, 14)}"
        agent, model = str(rng.choice(AGENTS)), str(rng.choice(MODELS))
        t = 0

        def add(turn_type, role, content="", tool=None, path=None, cmd=None, payload=None):
            nonlocal t
            rows.append({"session_id": sid, "turn_number": t, "turn_type": turn_type, "role": role, "content": content,
                         "tool_name": tool, "tool_call_id": f"tc{t}" if tool else None, "file_path": path, "command": cmd,
                         "pattern": None, "category": None, "bash_category": "git" if cmd and cmd.startswith("git") else None,
                         "agent": agent, "model": model, "repo_id": repo, "tool_input_json": payload})
            t += 1

        add("user_prompt", "user", "Please fix the handler bug and make the tests pass.")
        if rng.random() < 0.3:
            add("assistant_thinking", "assistant", "thinking about the approach")
        if rng.random() < 0.8:
            add("assistant_response", "assistant", "I'll work through this. Let me start by reading the code.")
        n_rounds = int(rng.integers(1, 5))
        if rng.random() < 0.3:
            todo = [{"content": x, "status": "pending"} for x in ["Read the handler", "Fix the bug", "Run the tests"]]
            add("tool_use", "tool_use", "{}", "TodoWrite", payload=json.dumps({"todos": todo}))
        for r in range(n_rounds):
            if rng.random() < 0.8:
                add("assistant_response", "assistant", "Let me inspect the next part, then I'll edit it.")
            for _ in range(int(rng.integers(1, 9))):
                tool, cmd = TOOLS[int(rng.integers(0, len(TOOLS)))]
                path = str(rng.choice(FILES)) if cmd is None else None
                add("tool_use", "tool_use", "{}", tool, f"/workspace/proj/{path}" if path else None, cmd)
                add("tool_result", "tool_result", "ok")
            if rng.random() < 0.3:
                todo = [{"content": x, "status": "completed"} for x in ["Read the handler", "Fix the bug", "Run the tests"]]
                add("tool_use", "tool_use", "{}", "TodoWrite", payload=json.dumps({"todos": todo}))
        if rng.random() < 0.25:
            add("assistant_thinking", "assistant", "wrapping up now")
        if rng.random() < 0.92:
            add("assistant_response", "assistant", "I updated the handler and ran the tests. All tests pass. "
                                                   "I did not modify the config. Changes are in src/handler.py.")
        sess.append({"session_id": sid, "repo_id": repo, "user_id": "u", "agent": agent, "strategy": "manual-commit",
                     "turn_count": t, "tool_call_count": 0.0, "duration_seconds": 10.0, "prompt_count": 1,
                     "files_touched_count": 1, "user_persona": "x", "session_success": float(rng.integers(0, 100)),
                     "agent_percentage": 80.0, "agent_lines": float(rng.integers(10, 200)),
                     "human_added": float(rng.integers(0, 5)), "human_modified": float(rng.integers(0, 3)),
                     "human_removed": float(rng.integers(0, 3)), "total_committed": 100.0, "created_at": "2026-01-01"})
    raw = data_dir / "raw" / "swechat"
    raw.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(raw / "conversations.parquet", index=False)
    pd.DataFrame(sess).to_parquet(raw / "sessions.parquet", index=False)


def seed_model_outputs(data_dir: pathlib.Path, seed: int) -> None:
    """Write the fake cached responses and the baseline interim tables."""
    rng = np.random.default_rng(seed)
    mod02 = _load("data_processing/02_extract_narrative_units.py", "mod02")
    df = pd.read_parquet(data_dir / "raw" / "swechat" / "conversations.parquet")
    client = LLMClient(SNAPSHOT, n_runs=1, temperature=0.0, max_tokens=4096, api_key="unused",
                       cache_dir=data_dir / "cache" / "llm")
    spans = segment(df)

    def seed_one(system, user, obj):
        client._cache_path(client._key(system, user, 0)).write_text(
            json.dumps({"text": json.dumps(obj), "snapshot": SNAPSHOT, "provider": "anthropic"}))

    prose_rows, claim_rows = [], []
    usable, items = mod02.build_items(spans[spans.span_role == "prospective"], "plan_extraction.txt", None)
    for r, (sys_p, user) in zip(usable, items):
        units = [] if rng.random() < 0.3 else PLANS[int(rng.integers(0, len(PLANS)))]
        seed_one(sys_p, user, [{"text": u, "order": j + 1} for j, u in enumerate(units)])
        prose_rows += [{"session_id": r.session_id, "turn_number": r.turn_number, "unit_index": j, "text": u,
                        "source": "prose", "agreement": 1.0, "order": j + 1} for j, u in enumerate(units)]
    usable, items = mod02.build_items(spans[spans.span_role == "retrospective"], "claim_extraction.txt", None)
    for r, (sys_p, user) in zip(usable, items):
        picks = [CLAIMS[i] for i in rng.choice(len(CLAIMS), int(rng.integers(0, 6)), replace=False)]
        seed_one(sys_p, user, picks)
        claim_rows += [{"session_id": r.session_id, "turn_number": r.turn_number, "unit_index": j, "text": c["text"],
                        "source": "claim", "agreement": 1.0, "claim_type": c["type"], "target": c["target"],
                        "verifiable": c["verifiable"]} for j, c in enumerate(picks)]
    interim = data_dir / "interim"
    pd.concat([structured_plans_legacy(df), pd.DataFrame(prose_rows)], ignore_index=True).to_parquet(
        interim / "plan_units.parquet", index=False)
    pd.DataFrame(claim_rows).to_parquet(interim / "claim_units.parquet", index=False)
    spans.to_parquet(interim / "narrative_spans.parquet", index=False)


def add_adjudication_and_probe(data_dir: pathlib.Path, seed: int) -> None:
    """Stand in for the cached adjudicator and probe in the baseline tables."""
    rng = np.random.default_rng(seed)
    processed, interim = data_dir / "processed", data_dir / "interim"
    cal = pd.read_parquet(processed / "claim_alignments.parquet")
    acts = pd.read_parquet(interim / "actions.parquet")
    n = acts.groupby("session_id").size()
    weak = cal.match_method.isin(["none", "type", "non_action_type"])
    verdicts = rng.choice(["llm_supported", "llm_partial", "llm_unsupported"], int(weak.sum()), p=[.5, .25, .25])
    cal.loc[weak, "match_method"] = verdicts
    picks = [int(rng.integers(0, n[s])) if v != "llm_unsupported" else None for s, v in zip(cal.loc[weak, "session_id"], verdicts)]
    cal["matched_action_index"] = cal.matched_action_index.astype("float64")
    cal.loc[weak, "matched_action_index"] = pd.array(picks, dtype="float64")
    cal.loc[weak, "supported"] = verdicts != "llm_unsupported"
    cal["verifiable"] = cal.verifiable.astype(bool)
    cal.to_parquet(processed / "claim_alignments.parquet", index=False)

    spans = pd.read_parquet(interim / "narrative_spans.parquet")
    retro = spans[(spans.span_role == "retrospective") & (spans.content.fillna("").str.len() >= 20)]
    probe_sys, probe_tpl = _load("data_processing/02_extract_narrative_units.py", "mod02b").load_prompt(
        "reconstruction_probe.txt")
    client = LLMClient(SNAPSHOT, n_runs=1, temperature=0.0, max_tokens=4096, api_key="unused",
                       cache_dir=data_dir / "cache" / "llm")
    rows = []
    for r in retro.itertuples():
        if r.session_id not in n.index:
            continue
        got = [{"action_type": "write", "target": "src/handler.py"}, {"action_type": "execute", "target": "pytest"}]
        user = probe_tpl.replace("{REPORT}", str(r.content)[:6000])
        client._cache_path(client._key(probe_sys, user, 0)).write_text(
            json.dumps({"text": json.dumps(got), "snapshot": SNAPSHOT, "provider": "anthropic"}))
        rows.append({"session_id": r.session_id, "reconstruction_precision": float(rng.random()),
                     "reconstruction_recall": float(rng.random()), "reconstruction_f1": float(rng.random()),
                     "n_recovered": 2, "n_true": int(n[r.session_id])})
    al = pd.read_parquet(processed / "alignments.parquet")
    al = al.drop(columns=[c for c in al if c.startswith("reconstruction_")], errors="ignore")
    al.merge(pd.DataFrame(rows), on="session_id", how="outer").to_parquet(processed / "alignments.parquet", index=False)


__all__ = ["build_raw", "seed_model_outputs", "add_adjudication_and_probe", "text_type"]
