#!/usr/bin/env python
"""Segments agent narration and extracts plan units and claim units."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.config import load_config                              # noqa: E402
from src.costs import check_cap, estimate, record_spend, spent_so_far  # noqa: E402
from src.io_utils import run_manifest, save_csv, save_json, save_txt  # noqa: E402
from src.llm_client import LLMClient, LLMError                  # noqa: E402
from src.logging_utils import fmt_int, start_run                # noqa: E402
from src.narrative import (                                     # noqa: E402
    STRUCTURED_TOOLS, payload_shape, segment, structured_plans_dedup, structured_plans_legacy,
)
from src.paths import DATA_INTERIM, DATA_RAW, Outputs, PROMPTS_DIR, rel  # noqa: E402

OUT = Outputs(__file__)

NEEDED = ["session_id", "turn_number", "turn_type", "role", "content",
          "tool_name", "tool_input_json", "agent", "model", "repo_id"]
MIN_CHARS = 20


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=str(DATA_RAW / "swechat"))
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--structured-only", action="store_true",
                    help="skip every model call; structured plans only")
    ap.add_argument("--dry-run", action="store_true",
                    help="count uncached calls and estimate their cost; call nothing and write no tables")
    ap.add_argument("--allow-spend", action="store_true",
                    help="permit uncached calls, up to --max-usd")
    ap.add_argument("--max-usd", type=float, default=0.0)
    ap.add_argument("--max-calls", type=int, default=None, help="stop after N model calls")
    ap.add_argument("--workers", type=int, default=8)
    return ap.parse_args()


def load_prompt(name: str) -> tuple[str, str]:
    text = (PROMPTS_DIR / name).read_text()
    head, _, tail = text.partition("\nUSER\n")
    return head.replace("SYSTEM\n", "", 1).strip(), tail.strip()


def build_items(spans: pd.DataFrame, prompt_file: str, max_calls: int | None) -> tuple[list, list]:
    system, user_tpl = load_prompt(prompt_file)
    usable = [r for _, r in spans.iterrows() if len((r.content or "")) >= MIN_CHARS]
    if max_calls is not None:
        usable = usable[:max_calls]
    return usable, [(system, user_tpl.replace("{PROSE}", (r.content or "")[:6000])) for r in usable]


def parse_units(usable, results, kind: str, run) -> tuple[pd.DataFrame, int]:
    rows, n_bad = [], 0
    for r, res in zip(usable, results):
        parsed = None if res.error else res.json()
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
                row.update(claim_type=item.get("type", "action"), target=item.get("target"),
                           verifiable=bool(item.get("verifiable", False)))
            rows.append(row)
    if n_bad:
        run.warn(f"{n_bad} of {len(usable)} span(s) returned no usable JSON")
    return pd.DataFrame(rows), n_bad


def payload_examples(df: pd.DataFrame, seed: int) -> list[dict]:
    t = df[df.tool_name.isin(STRUCTURED_TOOLS) & (df.turn_type == "tool_use")]
    rows = []
    for tool, g in t.groupby("tool_name"):
        for _, r in g.sample(min(3, len(g)), random_state=seed).iterrows():
            raw = r.get("tool_input_json") or r.get("content") or ""
            try:
                obj = json.loads(raw) if isinstance(raw, str) else raw
            except Exception:
                obj = None
            rows.append({"tool": tool, "shape": payload_shape(obj)})
    return rows


def tool_counts(df: pd.DataFrame, raw: pd.DataFrame, dedup: pd.DataFrame) -> pd.DataFrame:
    rows = df[df.tool_name.isin(STRUCTURED_TOOLS)]
    t = rows[rows.turn_type == "tool_use"]
    calls = t.groupby("tool_name").agg(calls=("session_id", "size"), sessions=("session_id", "nunique"))
    calls["rows_incl_results"] = rows.groupby("tool_name").size()
    calls["sessions_with_units_raw"] = raw.groupby("tool_name").session_id.nunique()
    calls["units_raw"] = raw.groupby("tool_name").size()
    calls["units_dedup"] = dedup.groupby("tool_name").size()
    calls["revised"] = dedup[dedup.revised].groupby("tool_name").size()
    return calls.fillna(0).astype(int).reset_index()


def build_txt(seg, counts, plans, claims, stats) -> str:
    W = 78
    L = ["=" * W, "  NARRATIVE EXTRACTION REPORT", "=" * W, "", "-" * W, "SEGMENTATION", "-" * W]
    L += [f"  {k:<40} {fmt_int(v):>9}" for k, v in seg.items()]
    L += ["", "-" * W, "STRUCTURED PLAN TOOLS", "-" * W,
          f"  {'tool':<14}{'calls':>8}{'rows':>8}{'sessions':>10}{'raw':>9}{'dedup':>9}{'revised':>9}"]
    L += [f"  {r.tool_name:<14}{r.calls:>8,}{r.rows_incl_results:>8,}{r.sessions:>10,}{r.units_raw:>9,}"
          f"{r.units_dedup:>9,}{r.revised:>9,}" for r in counts.itertuples()]
    L += ["  calls are tool_use rows; rows also count the tool_result row each call produces"]
    L += ["", "-" * W, "UNITS", "-" * W, f"  plan units    {len(plans):>9,}", f"  claim units   {len(claims):>9,}"]
    if len(claims) and "claim_type" in claims:
        L += [f"     {str(k):<12} {fmt_int(n):>8}" for k, n in claims.claim_type.value_counts(dropna=False).items()]
    L += ["", "-" * W, "MODEL CALLS", "-" * W, f"  {json.dumps(stats.get('llm'), default=str)}"]
    return "\n".join(L + ["", "=" * W])


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    src = pathlib.Path(args.input) / "conversations.parquet"
    seed = args.seed or cfg.run.seed

    run.config_block({"input": rel(src), "sample": args.sample or "all sessions",
                      "mode": "dry run" if args.dry_run else "structured only" if args.structured_only
                      else "cached model outputs", "llm snapshot": cfg.llm.extractor_snapshot,
                      "max spend usd": args.max_usd if args.allow_spend else 0})
    if not src.exists():
        run.fail(f"{rel(src)} not found", "python data_collection/01_fetch_primary_corpora.py")

    with run.step("reading and sampling", total=5) as st:
        import pyarrow.parquet as pq
        avail = set(pq.ParquetFile(src).schema.names)
        df = pd.read_parquet(src, columns=[c for c in NEEDED if c in avail])
        if args.sample:
            keep = (pd.Series(sorted(df.session_id.unique()))
                    .sample(min(args.sample, df.session_id.nunique()), random_state=seed))
            df = df[df.session_id.isin(set(keep))]
        st.detail(f"{fmt_int(df.session_id.nunique())} sessions")

    with run.step("segmenting narrative spans") as st:
        legacy = segment(df)
        spans = segment(df, fix_thinking=True)
        think = df[df.turn_type == "assistant_thinking"]
        last_act = df[df.turn_type == "tool_use"].groupby("session_id").turn_number.max()
        last_resp = legacy[legacy.span_role == "retrospective"].set_index("session_id").turn_number
        retro_early = last_resp.index.intersection(last_act.index)
        seg = {"prospective spans (paper rule)": int((legacy.span_role == "prospective").sum()),
               "prospective spans (paper rule, usable text)":
                   int(((legacy.span_role == "prospective") & (legacy.n_chars >= MIN_CHARS)).sum()),
               "prospective spans (D7 rule)": int((spans.span_role == "prospective").sum()),
               "spans changed by D7": int((legacy.span_role != spans.span_role).sum()),
               "self-reports (retrospective spans)": int((spans.span_role == "retrospective").sum()),
               "self-reports of at least 20 characters":
                   int(((spans.span_role == "retrospective") & (spans.n_chars >= MIN_CHARS)).sum()),
               "self-reports followed by a tool call":
                   int((last_resp.loc[retro_early] < last_act.loc[retro_early]).sum()),
               "sessions with a thinking turn": int(think.session_id.nunique()),
               "median thinking length (characters)": int(think.content.fillna("").str.len().median())
               if len(think) else 0}
        st.detail(f"{seg['spans changed by D7']} spans changed")

    with run.step("structured plans") as st:
        raw, dedup = structured_plans_legacy(df), structured_plans_dedup(df)
        counts = tool_counts(df, raw, dedup)
        st.detail(f"{fmt_int(len(raw))} raw, {fmt_int(len(dedup))} deduplicated")

    prose_plans, claims, llm_stats = pd.DataFrame(), pd.DataFrame(), None
    n_bad, n_attempted = 0, 0
    plan_est = None
    if not args.structured_only:
        try:
            client = LLMClient(cfg.llm.extractor_snapshot, cfg)
        except LLMError as e:
            run.fail(str(e).splitlines()[0], "Pin a snapshot in config/config.yaml.")
        with run.step("model outputs (cache)") as st:
            pro = spans[spans.span_role == "prospective"]
            retro = spans[spans.span_role == "retrospective"]
            p_use, p_items = build_items(pro, "plan_extraction.txt", args.max_calls)
            c_use, c_items = build_items(retro, "claim_extraction.txt", args.max_calls)
            items = p_items + c_items
            hit, miss = client.cache_status(items)
            plan_est = estimate(items, hit, miss, client.snapshot, cfg, output_tokens_per_call=120)
            run.note(f"{hit:,} cached, {len(miss):,} uncached, estimated cost {plan_est.usd:.4f} USD")
            n_attempted = len(items)
            if args.dry_run:
                st.detail("dry run: no calls made")
            else:
                if miss and not args.allow_spend:
                    run.fail(f"{len(miss):,} prompts are not cached and spending is off.",
                             "Run --dry-run and check the prompts, or pass --allow-spend --max-usd N.")
                if miss:
                    check_cap(plan_est.usd, spent_so_far(), min(args.max_usd, float(cfg.spend["round_cap_usd"])), "02 extraction")
                    ok, msg = client.preflight()
                    if not ok:
                        run.fail(f"The model rejected a test call: {msg}", "Check the API key in .env.")
                    record_spend(plan_est.usd)
                only = not args.allow_spend
                cb = lambda d, n: st.progress(d, n, f"{d}/{n} spans")
                prose_plans, bad_p = parse_units(p_use, client.map(p_items, workers=args.workers, progress=cb,
                                                                   cache_only=only), "prose", run)
                claims, bad_c = parse_units(c_use, client.map(c_items, workers=args.workers, progress=cb,
                                                              cache_only=only), "claim", run)
                n_bad, llm_stats = bad_p + bad_c, client.summary()
                st.detail(f"{fmt_int(len(prose_plans))} plan units, {fmt_int(len(claims))} claims")

    plans = pd.concat([dedup, prose_plans], ignore_index=True) if len(prose_plans) else dedup

    with run.step("writing outputs") as st:
        both = 0
        if len(plans) and plans.source.nunique() > 1:
            by = plans.groupby("source").session_id.apply(set)
            both = len(by.get("structured", set()) & by.get("prose", set()))
        stats = {"n_sessions": int(df.session_id.nunique()), "n_spans": int(len(spans)), "segmentation": seg,
                 "n_plan_units": int(len(plans)), "n_claim_units": int(len(claims)),
                 "n_structured_raw": int(len(raw)), "n_structured_dedup": int(len(dedup)),
                 "sessions_with_both_sources": both, "n_spans_attempted": n_attempted, "n_spans_unparseable": n_bad,
                 "dry_run_estimate": plan_est.as_dict() if plan_est else None, "llm": llm_stats,
                 "structured_tools": counts.to_dict("records"), "payload_examples": payload_examples(df, seed)}
        if not args.dry_run:
            DATA_INTERIM.mkdir(parents=True, exist_ok=True)
            for name, frame in (("narrative_spans_v2", spans), ("plan_units_v2", plans), ("claim_units_v2", claims)):
                p = DATA_INTERIM / f"{name}.parquet"
                (frame if len(frame) else pd.DataFrame(columns=["session_id"])).to_parquet(p, index=False)
                run.wrote(p, rows=len(frame))
            save_csv(spans.span_role.value_counts().rename_axis("span_role").reset_index(name="n"),
                     OUT.csv("span_counts_v2.csv"), run)
            save_csv(counts, OUT.csv("structured_tool_counts.csv"), run)
        name = "extraction_dry_run.json" if args.dry_run else "extraction_stats_v2.json"
        save_json(stats, OUT.json(name), run, manifest=run_manifest(run, cfg, inputs=[src]))
        if not args.dry_run:
            save_txt(build_txt(seg, counts, plans, claims, stats), OUT.txt("extraction_report_v2.txt"), run)
        st.detail("done")

    run.summary({"sessions": int(df.session_id.nunique()), "spans changed by D7": seg["spans changed by D7"],
                 "structured units raw": len(raw), "structured units dedup": len(dedup),
                 "plan units": len(plans), "claim units": len(claims),
                 "uncached prompts": plan_est.n_uncached if plan_est else "n/a"})
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
