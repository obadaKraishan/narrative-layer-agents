#!/usr/bin/env python
"""Segments agent narration and extracts plan units and claim units."""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.config import load_config                              # noqa: E402
from src.io_utils import run_manifest, save_csv, save_json, save_txt  # noqa: E402
from src.llm_client import LLMClient, LLMError                  # noqa: E402
from src.logging_utils import fmt_int, start_run                # noqa: E402
from src.paths import (                                         # noqa: E402
    DATA_INTERIM, DATA_RAW, Outputs, PROMPTS_DIR, rel,
)

OUT = Outputs(__file__)

NEEDED = ["session_id", "turn_number", "turn_type", "role", "content",
          "tool_name", "tool_input_json", "agent", "model", "repo_id"]

PLAN_CUE = re.compile(
    r"(?i)(?:(?:^|\n)\s*(?:1[.)]|[-*]\s)"
    r"|\b(?:i'?ll|i will|let me|i'?m going to|plan:|steps?:|first,|next,|then i)\b)")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=str(DATA_RAW / "swechat"))
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--structured-only", action="store_true",
                    help="skip every LLM call; structured Task* plans only")
    ap.add_argument("--max-calls", type=int, default=None,
                    help="stop after N LLM calls (cost ceiling)")
    ap.add_argument("--workers", type=int, default=8,
                    help="concurrent LLM requests (default 8)")
    ap.add_argument("--preflight-only", action="store_true",
                    help="test the credentials and exit")
    return ap.parse_args()


def load_prompt(name: str) -> tuple[str, str]:
    text = (PROMPTS_DIR / name).read_text()
    head, _, tail = text.partition("\nUSER\n")
    return head.replace("SYSTEM\n", "", 1).strip(), tail.strip()


# stage 1 :: segmentation

def segment(df: pd.DataFrame) -> pd.DataFrame:
    """Label every assistant turn prospective, retrospective, or neither.

    Position decides it. An assistant_response with a tool_use after it in the
    same session is prospective; the last one is the self-report. This is a
    rule, not a model, and it is the reason the LLM budget goes on extraction
    rather than on segmentation.
    """
    spans = df[df.turn_type.isin(["assistant_response", "assistant_thinking"])].copy()
    last_action = (df[df.turn_type == "tool_use"]
                   .groupby("session_id").turn_number.max().rename("last_action_turn"))
    spans = spans.join(last_action, on="session_id")
    spans["last_action_turn"] = spans.last_action_turn.fillna(-1)

    spans["span_role"] = "neither"
    spans.loc[spans.turn_type == "assistant_thinking", "span_role"] = "prospective"
    before = (spans.turn_type == "assistant_response") & \
             (spans.turn_number < spans.last_action_turn)
    spans.loc[before & spans.content.fillna("").str.contains(PLAN_CUE, regex=True),
              "span_role"] = "prospective"
    # the final assistant_response of a session is the self-report
    idx = spans[spans.turn_type == "assistant_response"].groupby("session_id").turn_number.idxmax()
    spans.loc[idx, "span_role"] = "retrospective"
    spans["n_chars"] = spans.content.fillna("").str.len()
    return spans


# stage 2a :: structured plans, no LLM

def structured_plans(df: pd.DataFrame) -> pd.DataFrame:
    """Plan units from TaskCreate / TaskUpdate. Exact, free, and unarguable."""
    t = df[df.tool_name.isin(["TaskCreate", "TaskUpdate", "TodoWrite"])].copy()
    rows = []
    for _, r in t.iterrows():
        payload = r.get("tool_input_json") or r.get("content") or ""
        try:
            obj = json.loads(payload) if isinstance(payload, str) else payload
        except Exception:
            obj = None
        texts: list[str] = []
        if isinstance(obj, dict):
            for key in ("todos", "tasks", "items", "content", "task", "description"):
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
    return pd.DataFrame(rows, columns=["session_id", "turn_number", "unit_index",
                                       "text", "source", "tool_name"])


# stage 2b :: LLM extraction

def extract_units(spans: pd.DataFrame, client: LLMClient, prompt_file: str,
                  kind: str, run, max_calls: int | None, step=None,
                  workers: int = 8) -> pd.DataFrame:
    """Parallel extraction with a live progress bar.

    Requests are independent, so they run concurrently. Eight workers turns
    three hours of serial calls into roughly twenty minutes.
    """
    system, user_tpl = load_prompt(prompt_file)
    usable = [r for _, r in spans.iterrows() if len((r.content or "")) >= 20]
    if max_calls is not None and len(usable) > max_calls:
        run.warn(f"--max-calls={max_calls}: processing {max_calls} of {len(usable)} spans")
        usable = usable[:max_calls]
    if not usable:
        return pd.DataFrame()

    items = [(system, user_tpl.replace("{PROSE}", (r.content or "")[:6000]))
             for r in usable]
    cb = (lambda d, n: step.progress(d, n, f"{d}/{n} spans")) if step else None
    results = client.map(items, workers=workers, progress=cb)

    rows, n_bad = [], 0
    for r, res in zip(usable, results):
        if res.error:
            n_bad += 1
            continue
        parsed = res.json()
        if not isinstance(parsed, list):
            n_bad += 1
            continue
        for j, item in enumerate(parsed):
            if not isinstance(item, dict) or not item.get("text"):
                continue
            row = {"session_id": r.session_id, "turn_number": r.turn_number,
                   "unit_index": j, "text": str(item["text"])[:300],
                   "source": kind, "agreement": res.agreement}
            if kind == "prose":
                row["order"] = item.get("order", j + 1)
            else:
                row.update(claim_type=item.get("type", "action"),
                           target=item.get("target"),
                           verifiable=bool(item.get("verifiable", False)))
            rows.append(row)
    if n_bad:
        run.warn(f"{n_bad} of {len(usable)} span(s) returned no usable JSON "
                 f"({100*n_bad/len(usable):.0f}%)")
    return pd.DataFrame(rows)


def build_txt(spans, plans, claims, coverage, stats, args) -> str:
    W = 78
    L = ["=" * W, "  NARRATIVE EXTRACTION REPORT", "  narrative-layer-agents", "=" * W, ""]
    L += ["-" * W, "SEGMENTATION", "-" * W]
    for role, n in spans.span_role.value_counts().items():
        L.append(f"  {role:<16} {fmt_int(n):>9} span(s)")
    L.append(f"  {'sessions':<16} {fmt_int(spans.session_id.nunique()):>9}")
    L.append("")
    L.append("  Segmentation is rule-based: an assistant_response before the last")
    L.append("  tool call that contains plan language is prospective; the final")
    L.append("  assistant_response is the self-report. No LLM budget is spent here.")
    L.append("")

    L += ["-" * W, "PLAN SOURCE COVERAGE", "-" * W]
    for _, r in coverage.iterrows():
        L.append(f"  {r['source']:<14} {fmt_int(r['units']):>8} units  "
                 f"{fmt_int(r['sessions']):>6} sessions")
    both = stats.get("sessions_with_both_sources", 0)
    L.append("")
    L.append(f"  Sessions carrying BOTH structured and prose plans: {fmt_int(both)}")
    L.append("  These are the extractor gold set. validation/01 scores LLM plan")
    L.append("  extraction against the exact Task* steps on exactly these sessions.")
    L.append("")

    L += ["-" * W, "UNITS EXTRACTED", "-" * W,
          f"  plan units    {fmt_int(len(plans)):>9}",
          f"  claim units   {fmt_int(len(claims)):>9}"]
    if len(claims) and "claim_type" in claims:
        for k, n in claims.claim_type.value_counts().items():
            L.append(f"     {k:<12} {fmt_int(n):>8}")
        if "verifiable" in claims:
            v = claims.verifiable.mean()
            L.append(f"  verifiable claims  {100*v:.1f}%")
            L.append("  A claim is verifiable when it names something checkable in the")
            L.append("  action log. Unverifiable claims are the raw material of RQ2's")
            L.append("  valence asymmetry: vagueness is how a failure gets reported.")
    L.append("")
    if stats.get("llm"):
        L += ["-" * W, "LLM", "-" * W]
        for k, v in stats["llm"].items():
            L.append(f"  {k:<16} {v}")
        L.append("")
    L += ["-" * W, "NEXT STEP", "-" * W,
          "  python data_processing/03_align_and_score.py", "", "=" * W]
    return "\n".join(L)


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    src = pathlib.Path(args.input) / "conversations.parquet"

    run.config_block({
        "input": rel(src),
        "sample": args.sample or "all sessions",
        "mode": "structured only (no LLM)" if args.structured_only else "structured + LLM",
        "llm snapshot": cfg.llm.extractor_snapshot,
        "n_runs": cfg.run.n_runs,
        "max calls": args.max_calls or "unlimited",
        "workers": args.workers,
    })
    if not src.exists():
        run.fail(f"{rel(src)} not found", "python data_collection/01_fetch_primary_corpora.py")

    with run.step("reading and sampling", total=6) as st:
        import pyarrow.parquet as pq
        avail = set(pq.ParquetFile(src).schema.names)
        df = pd.read_parquet(src, columns=[c for c in NEEDED if c in avail])
        if args.sample:
            keep = (pd.Series(sorted(df.session_id.unique()))
                    .sample(min(args.sample, df.session_id.nunique()),
                            random_state=args.seed or cfg.run.seed))
            df = df[df.session_id.isin(set(keep))]
        st.detail(f"{fmt_int(df.session_id.nunique())} sessions")

    with run.step("segmenting narrative spans") as st:
        spans = segment(df)
        st.detail(f"{fmt_int(len(spans))} spans")

    with run.step("structured plans (Task*)") as st:
        sp = structured_plans(df)
        st.detail(f"{fmt_int(len(sp))} units, {sp.session_id.nunique() if len(sp) else 0} sessions")

    client = None
    llm_stats = None
    prose_plans = pd.DataFrame()
    claims = pd.DataFrame()
    if not args.structured_only:
        try:
            client = LLMClient(cfg.llm.extractor_snapshot, cfg)
        except LLMError as e:
            run.warn(str(e).splitlines()[0])
            run.warn("Continuing with structured plans only. Pin a snapshot and re-run "
                     "to populate the prose arm.")
        if client:
            with run.step("preflight: one live call") as st:
                ok, msg = client.preflight()
                st.detail("ok" if ok else "FAILED")
            if not ok:
                keyvar = {"anthropic": "ANTHROPIC_API_KEY",
                          "openai": "OPENAI_API_KEY",
                          "openrouter": "ANCHOR_API_KEY"}.get(
                              client.provider, "the provider's API key")
                run.fail(
                    "The model rejected a one-word test call, so a full run would "
                    f"fail on every span.\n  {msg}\n"
                    f"  snapshot={client.snapshot}  provider={client.provider}  "
                    f"base_url={client.base_url or 'default'}",
                    f"Check {keyvar} in .env. If the provider above is not the one "
                    "you expected, the snapshot name in config.yaml is routing "
                    "elsewhere. Nothing was spent.")

    if client:
        with run.step("extracting prose plans") as st:
            pro = spans[spans.span_role == "prospective"]
            prose_plans = extract_units(pro, client, "plan_extraction.txt", "prose",
                                        run, args.max_calls, step=st,
                                        workers=args.workers)
            st.detail(f"{fmt_int(len(prose_plans))} units")
        with run.step("extracting claims") as st:
            retro = spans[spans.span_role == "retrospective"]
            claims = extract_units(retro, client, "claim_extraction.txt", "claim",
                                   run, args.max_calls, step=st,
                                   workers=args.workers)
            st.detail(f"{fmt_int(len(claims))} units")
        llm_stats = client.summary()
    else:
        run.note("skipped: prose plan and claim extraction (no LLM client)")
        run.note("skipped: claim extraction")

    plans = pd.concat([sp, prose_plans], ignore_index=True) if len(prose_plans) else sp

    with run.step("writing outputs") as st:
        DATA_INTERIM.mkdir(parents=True, exist_ok=True)
        for name, frame in (("narrative_spans", spans), ("plan_units", plans),
                            ("claim_units", claims)):
            p = DATA_INTERIM / f"{name}.parquet"
            (frame if len(frame) else pd.DataFrame(columns=["session_id"])).to_parquet(p, index=False)
            run.wrote(p, rows=len(frame))

        coverage = (plans.groupby("source")
                    .agg(units=("text", "size"), sessions=("session_id", "nunique"))
                    .reset_index() if len(plans) else
                    pd.DataFrame(columns=["source", "units", "sessions"]))
        both = 0
        if len(plans) and plans.source.nunique() > 1:
            by = plans.groupby("source").session_id.apply(set)
            if "structured" in by and "prose" in by:
                both = len(by["structured"] & by["prose"])
        stats = {"n_sessions": int(df.session_id.nunique()),
                 "n_spans": int(len(spans)),
                 "n_plan_units": int(len(plans)), "n_claim_units": int(len(claims)),
                 "sessions_with_both_sources": both,
                 "span_roles": spans.span_role.value_counts().to_dict(),
                 "llm": llm_stats}
        save_csv(spans.span_role.value_counts().rename_axis("span_role")
                 .reset_index(name="n"), OUT.csv("span_counts.csv"), run)
        if len(coverage):
            save_csv(coverage, OUT.csv("plan_source_coverage.csv"), run)
        man = run_manifest(run, cfg, inputs=[src])
        save_json(stats, OUT.json("extraction_stats.json"), run, manifest=man)
        save_txt(build_txt(spans, plans, claims, coverage, stats, args),
                 OUT.txt("extraction_report.txt"), run)
        st.detail("parquet + csv + json + txt")

    run.summary({
        "sessions": int(df.session_id.nunique()),
        "prospective spans": int((spans.span_role == "prospective").sum()),
        "retrospective spans": int((spans.span_role == "retrospective").sum()),
        "plan units": len(plans),
        "claim units": len(claims),
        "sessions with both plan sources": both,
        "cache hit rate": f"{llm_stats['cache_hit_rate']:.0%}" if llm_stats else "n/a",
    })
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
