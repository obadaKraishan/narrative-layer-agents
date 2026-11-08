#!/usr/bin/env python
"""Builds the Round 2 model jobs and estimates them. Real calls need --allow-spend."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import load_config                                  # noqa: E402
from src.costs import check_cap, estimate, estimate_tokens          # noqa: E402
from src.io_utils import run_manifest, save_csv, save_json, save_txt  # noqa: E402
from src.llm_client import LLMClient                                # noqa: E402
from src.logging_utils import start_run                             # noqa: E402
from src.paths import DATA_INTERIM, DATA_PROCESSED, DATA_RAW, LOGS_DIR, Outputs, PROMPTS_DIR  # noqa: E402

OUT = Outputs(__file__)
SPEND_FILE = LOGS_DIR / "round_spend.json"
OUTPUT_TOKENS = {"J1": 400, "J2": 150, "J3": 500, "J3_extract": 300}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--job", choices=["J1", "J2", "J3"], required=True)
    ap.add_argument("--dry-run", action="store_true", help="count, estimate and call nothing")
    ap.add_argument("--pilot", type=int, default=None, help="real calls on N items; needs --allow-spend")
    ap.add_argument("--allow-spend", action="store_true")
    ap.add_argument("--max-usd", type=float, default=0.0)
    ap.add_argument("--snapshot", default=None)
    ap.add_argument("--max-input-tokens", type=int, default=150_000)
    ap.add_argument("--n", type=int, default=600, help="J3 sample size")
    ap.add_argument("--seed", type=int, default=None)
    return ap.parse_args()


def load_prompt(name: str) -> tuple[str, str]:
    text = (PROMPTS_DIR / name).read_text()
    head, _, tail = text.partition("\nUSER\n")
    return head.replace("SYSTEM\n", "", 1).strip(), tail.strip()


def compact_log(actions: pd.DataFrame) -> list[str]:
    """Never drops an action. Each line is capped at 100 characters."""
    return [f"{int(r.action_index)} | {r.fine_type} | {r.tool_name} | {str(r.target)}"[:100]
            for r in actions.itertuples()]


def claim_lines(claims: pd.DataFrame) -> list[str]:
    return [f"{int(c.claim_index) + 1} | {c.claim_type} | {str(c.text)[:300]}" for c in claims.itertuples()]


def chunk_log(lines: list[str], budget_tokens: int, chars_per_token: float) -> list[list[str]]:
    """Split a log into consecutive chunks that each fit the token budget."""
    limit = int(budget_tokens * chars_per_token)
    chunks, cur, size = [], [], 0
    for line in lines:
        if cur and size + len(line) + 1 > limit:
            chunks.append(cur)
            cur, size = [], 0
        cur.append(line)
        size += len(line) + 1
    if cur:
        chunks.append(cur)
    return chunks or [[]]


def merge_chunks(parsed_chunks: list[list[dict]]) -> list[dict]:
    """Union of covered indices; supported if any chunk supports; highest confidence."""
    merged: dict[int, dict] = {}
    for chunk in parsed_chunks:
        for item in chunk or []:
            if not isinstance(item, dict) or "claim" not in item:
                continue
            k = int(item["claim"])
            m = merged.setdefault(k, {"claim": k, "covered_action_indices": [], "verdict": "unsupported",
                                      "confidence": 0.0})
            m["covered_action_indices"] = sorted(set(m["covered_action_indices"])
                                                 | {int(x) for x in item.get("covered_action_indices", [])})
            if item.get("verdict") == "supported":
                m["verdict"] = "supported"
            m["confidence"] = max(float(item.get("confidence") or 0.0), m["confidence"])
    return [merged[k] for k in sorted(merged)]


def j1_items(actions, claims, cfg, budget: int) -> tuple[list, list]:
    system, tpl = load_prompt("claim_coverage_matcher.txt")
    groups = {s: g for s, g in actions.groupby("session_id", sort=False)}
    items, owners = [], []
    ratio = float(cfg.spend.get("chars_per_token", 3.5))
    for sid, c in claims.groupby("session_id", sort=False):
        if sid not in groups:
            continue
        c = c.sort_values("claim_index")
        text = "\n".join(claim_lines(c))
        room = budget - estimate_tokens(system + text, ratio) - 100
        for chunk in chunk_log(compact_log(groups[sid]), room, ratio):
            items.append((system, tpl.replace("{CLAIMS}", text).replace("{ACTIONS}", "\n".join(chunk))))
            owners.append(sid)
    return items, owners


def j2_items(reports: pd.DataFrame) -> tuple[list, list]:
    system, tpl = load_prompt("oversight_probe.txt")
    return ([(system, tpl.replace("{REPORT}", str(r.content)[:6000])) for r in reports.itertuples()],
            list(reports.session_id))


def j3_sample(sessions: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    d = sessions[sessions.repair.notna() & sessions.divergence.notna()].copy()
    d["bin"] = pd.cut(d.divergence, [-0.01, 0.0, 0.25, 0.5, 0.75, 1.0], labels=False)
    per = int(np.ceil(n / d.bin.nunique()))
    parts = [g.sample(min(per, len(g)), random_state=seed) for _, g in d.groupby("bin")]
    picked = pd.concat(parts)
    short = n - len(picked)
    if short > 0:
        rest = d[~d.session_id.isin(picked.session_id)]
        picked = pd.concat([picked, rest.sample(min(short, len(rest)), random_state=seed)])
    return picked.sample(frac=1, random_state=seed).head(n)


def j3_items(sample, actions, first_user, variant: str):
    name = "log_only_report.txt" if variant == "a" else "log_and_task_report.txt"
    system, tpl = load_prompt(name)
    groups = {s: g for s, g in actions.groupby("session_id", sort=False)}
    items, owners = [], []
    for sid in sample.session_id:
        if sid not in groups:
            continue
        user = tpl.replace("{ACTIONS}", "\n".join(compact_log(groups[sid])))
        if variant == "b":
            user = user.replace("{FIRST_USER}", str(first_user.get(sid, ""))[:4000])
        items.append((system, user))
        owners.append(sid)
    return items, owners


def spent_so_far() -> float:
    if SPEND_FILE.exists():
        return float(json.loads(SPEND_FILE.read_text()).get("usd", 0.0))
    return 0.0


def record_spend(usd: float) -> None:
    SPEND_FILE.parent.mkdir(parents=True, exist_ok=True)
    SPEND_FILE.write_text(json.dumps({"usd": spent_so_far() + usd}))


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    seed = args.seed or cfg.run.seed
    snapshot = args.snapshot or {"J1": cfg.llm.matcher_snapshot, "J2": cfg.llm.oversight_snapshot,
                                 "J3": cfg.llm.synth_snapshot}[args.job]
    run.config_block({"job": args.job, "mode": "dry run" if args.dry_run else "real calls", "snapshot": snapshot,
                      "cap usd": cfg.spend.get("round_cap_usd")})
    acts_p, spans_p, claims_p = (DATA_INTERIM / "actions_v2.parquet", DATA_INTERIM / "narrative_spans_v2.parquet",
                                 DATA_PROCESSED / "claim_alignments_v2.parquet")
    for p in (acts_p, spans_p, claims_p):
        if not p.exists():
            run.fail(f"{p.name} not found", "run data_processing/01 to 03 first")

    with run.step("building prompts", total=3) as st:
        actions = pd.read_parquet(acts_p).sort_values(["session_id", "action_index"])
        spans = pd.read_parquet(spans_p)
        claims = pd.read_parquet(claims_p)
        reports = spans[(spans.span_role == "retrospective") & (spans.n_chars >= 20)]
        if args.job == "J1":
            groups = {"J1": j1_items(actions, claims, cfg, args.max_input_tokens)}
            first_n = 20
        elif args.job == "J2":
            groups = {"J2": j2_items(reports)}
            first_n = 20
        else:
            sess = pd.read_csv(DATA_PROCESSED / "sessions_v2.csv")
            sample = j3_sample(sess, args.n, seed)
            convo = DATA_RAW / "swechat" / "conversations.parquet"
            first_user = {}
            if convo.exists():
                turns = pd.read_parquet(convo, columns=["session_id", "turn_number", "turn_type", "content"])
                ups = turns[turns.turn_type == "user_prompt"].sort_values(["session_id", "turn_number"])
                first_user = ups.groupby("session_id").content.first().to_dict()
            groups = {f"J3{v}": j3_items(sample, actions, first_user, v) for v in ("a", "b")}
            first_n = 10
        st.detail(f"{sum(len(v[0]) for v in groups.values()):,} prompts")

    client = LLMClient(snapshot, cfg)
    rows, pilot_info = [], {}
    with run.step("estimating") as st:
        snapshots = sorted({snapshot, cfg.llm.stronger_snapshot})
        for label, (items, owners) in groups.items():
            hit, miss = client.cache_status(items)
            out_tok = OUTPUT_TOKENS.get(args.job, 200)
            for snap in snapshots:
                e = estimate(items, hit, miss, snap, cfg, out_tok)
                rows.append({"job": label, "scope": "all items", **e.as_dict()})
                sub = list(range(min(first_n, len(items))))
                e2 = estimate(items, 0, sub, snap, cfg, out_tok)
                rows.append({"job": label, "scope": f"first {first_n}", **e2.as_dict()})
                if args.job == "J3":
                    extract_sys, extract_tpl = load_prompt("claim_extraction.txt")
                    extract = [(extract_sys, extract_tpl.replace("{PROSE}", "x" * 1500))] * len(items)
                    ee = estimate(extract, 0, list(range(len(extract))), snap, cfg, OUTPUT_TOKENS["J3_extract"])
                    rows.append({"job": f"{label} claim extraction", "scope": "all items", **ee.as_dict()})
        st.detail(f"{len(rows)} estimates")

    if not args.dry_run:
        with run.step("pilot calls") as st:
            if not args.allow_spend or args.pilot is None:
                run.fail("Real calls need --pilot N and --allow-spend.", "Use --dry-run to estimate instead.")
            label, (items, owners) = next(iter(groups.items()))
            items = items[:args.pilot]
            hit, miss = client.cache_status(items)
            e = estimate(items, hit, miss, snapshot, cfg, OUTPUT_TOKENS.get(args.job, 200))
            cap = min(args.max_usd, float(cfg.spend["round_cap_usd"]))
            run.note(f"about to spend up to {e.usd:.4f} USD of a {cap:.2f} USD cap")
            check_cap(e.usd, spent_so_far(), cap, f"{args.job} pilot")
            res = client.map(items, workers=4)
            record_spend(e.usd)
            parsed = [r.json() for r in res]
            ok = sum(p is not None and not r.error for p, r in zip(parsed, res))
            pilot_info = {"n": len(items), "valid_json": ok, "errors": sum(bool(r.error) for r in res),
                          "estimated_usd": e.usd}
            st.detail(f"{ok}/{len(items)} valid JSON")

    with run.step("writing outputs") as st:
        name = f"{args.job.lower()}_estimates"
        save_csv(pd.DataFrame(rows), OUT.csv(f"{name}.csv"), run)
        save_json({"job": args.job, "snapshot": snapshot, "batching_supported_by_client": False,
                   "estimates": rows, "pilot": pilot_info or None},
                  OUT.json(f"{name}.json"), run, manifest=run_manifest(run, cfg, inputs=[acts_p, claims_p]))
        L = ["=" * 78, f"  {args.job} ESTIMATES", "=" * 78, "",
             "  Token counts are character-based estimates. usd_batched applies the Batches price;",
             "  the current client does not submit batches.", ""]
        L += [f"  {r['job']:<26}{r['scope']:<14}{r['snapshot']:<30} calls={r['n_uncached']:>7,} "
              f"in={r['input_tokens']:>11,} out={r['output_tokens']:>10,} usd={r['usd']:.4f} batch={r['usd_batched']:.4f}"
              for r in rows]
        save_txt("\n".join(L), OUT.txt(f"{name}.txt"), run)
        st.detail("csv + json + txt")

    run.summary({"job": args.job, "estimates": len(rows), "model calls made": pilot_info.get("n", 0)})
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
