#!/usr/bin/env python
"""Builds every model job, estimates it, and submits it through the Message Batches API."""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import batches as B                                        # noqa: E402
from src.config import load_config                                  # noqa: E402
from src.costs import (                                             # noqa: E402
    check_cap, estimate_tokens, record_spend, settle_spend, spend_ledger, spent_so_far,
)
from src.io_utils import run_manifest, save_csv, save_json, save_txt  # noqa: E402
from src.llm_client import LLMClient                                # noqa: E402
from src.logging_utils import start_run                             # noqa: E402
from src.narrative import segment                                   # noqa: E402
from src.paths import DATA_CACHE, DATA_INTERIM, DATA_PROCESSED, DATA_RAW, Outputs, PROMPTS_DIR, REPO_ROOT  # noqa: E402

OUT = Outputs(__file__)
JOBS = ("extract", "probe", "adjudicate", "J1", "J2", "J3", "J3x")
SNAPSHOT_KEY = {"extract": "extractor_snapshot", "probe": "probe_snapshot", "adjudicate": "probe_snapshot",
                "J1": "matcher_snapshot", "J2": "oversight_snapshot", "J3": "synth_snapshot",
                "J3x": "extractor_snapshot"}
GROUPS = {"extract": ("plans", "claims"), "probe": ("probe",), "adjudicate": ("adjudicate",), "J1": ("J1",),
          "J2": ("J2",), "J3": ("J3a", "J3b"), "J3x": ("J3ax", "J3bx")}
OUTPUT_TOKENS = {"plans": 120, "claims": 300, "probe": 400, "adjudicate": 80, "J1": 400, "J2": 150,
                 "J3a": 500, "J3b": 500, "J3x": 300}
STATE_DIR = DATA_CACHE / "batches"
MIN_CHARS = 20


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--job", choices=JOBS, required=True)
    ap.add_argument("--dry-run", action="store_true", help="count, estimate and call nothing")
    ap.add_argument("--submit", action="store_true", help="submit the uncached prompts as batches")
    ap.add_argument("--collect", action="store_true", help="poll the job's batches and write finished results")
    ap.add_argument("--sample", type=int, default=None, help="random N prompts per group (a pilot)")
    ap.add_argument("--allow-spend", action="store_true")
    ap.add_argument("--max-usd", type=float, default=0.0)
    ap.add_argument("--snapshot", default=None)
    ap.add_argument("--max-input-tokens", type=int, default=150_000)
    ap.add_argument("--n", type=int, default=600, help="J3 sample size")
    ap.add_argument("--sessions", default=None, help="adjudicate: CSV with a session_id column")
    ap.add_argument("--seed", type=int, default=None)
    return ap.parse_args()


def load_prompt(name: str) -> tuple[str, str]:
    text = (PROMPTS_DIR / name).read_text()
    head, _, tail = text.partition("\nUSER\n")
    return head.replace("SYSTEM\n", "", 1).strip(), tail.strip()


def _script(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compact_log(actions: pd.DataFrame) -> list[str]:
    """Never drops an action. Each line is capped at 100 characters.

    Lines carry the labels the cached outputs were produced with (fine_type_round2, the parser before the
    test-run audit).
    """
    col = "fine_type_round2" if "fine_type_round2" in actions else "fine_type"
    return [f"{int(i)} | {t} | {tool} | {str(target)}"[:100]
            for i, t, tool, target in zip(actions.action_index, actions[col], actions.tool_name, actions.target)]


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
            try:
                k = int(item["claim"])
            except (TypeError, ValueError):
                continue
            m = merged.setdefault(k, {"claim": k, "covered_action_indices": [], "verdict": "unsupported",
                                      "confidence": 0.0})
            idx = {int(x) for x in item.get("covered_action_indices", []) or [] if str(x).lstrip("-").isdigit()}
            m["covered_action_indices"] = sorted(set(m["covered_action_indices"]) | idx)
            if item.get("verdict") == "supported":
                m["verdict"] = "supported"
            try:
                m["confidence"] = max(float(item.get("confidence") or 0.0), m["confidence"])
            except (TypeError, ValueError):
                pass
    return [merged[k] for k in sorted(merged)]


def legacy_spans(convo: pathlib.Path) -> pd.DataFrame:
    """The submitted paper's segmentation, which every original prompt was built from."""
    df = pd.read_parquet(convo, columns=["session_id", "turn_number", "turn_type", "content"])
    return segment(df)


def span_items(spans: pd.DataFrame, prompt: str, placeholder: str) -> tuple[list, list]:
    system, tpl = load_prompt(prompt)
    usable = [r for r in spans.itertuples() if len((r.content or "")) >= MIN_CHARS]
    return ([(system, tpl.replace(placeholder, (r.content or "")[:6000])) for r in usable],
            [r.session_id for r in usable])


def extract_items(convo: pathlib.Path) -> dict:
    spans = legacy_spans(convo)
    return {"plans": span_items(spans[spans.span_role == "prospective"], "plan_extraction.txt", "{PROSE}"),
            "claims": span_items(spans[spans.span_role == "retrospective"], "claim_extraction.txt", "{PROSE}")}


def probe_items(convo: pathlib.Path) -> dict:
    spans = legacy_spans(convo)
    with_log = set(pd.read_parquet(DATA_INTERIM / "actions.parquet", columns=["session_id"]).session_id)
    retro = spans[(spans.span_role == "retrospective") & spans.session_id.isin(with_log)]
    return {"probe": span_items(retro, "reconstruction_probe.txt", "{REPORT}")}


def adjudicate_items(sessions: set) -> dict:
    """The submitted paper's adjudicator prompts for every weak claim in the given sessions."""
    mod03 = _script("data_processing/03_align_and_score.py", "mod03")
    actions = pd.read_parquet(DATA_INTERIM / "actions.parquet")
    claims = pd.read_parquet(DATA_INTERIM / "claim_units.parquet")
    system, tpl = load_prompt("alignment_adjudication.txt")
    by_sess = {s: g for s, g in actions.groupby("session_id")}
    items, owners = [], []
    for _, c in claims.iterrows():
        acts = by_sess.get(c.session_id)
        if c.session_id not in sessions or acts is None or not len(acts):
            continue
        m = mod03.match_claim(c.to_dict(), acts)
        if m["match_method"] not in ("none", "type", "non_action_type"):
            continue
        listing = "\n".join(f"{int(r.action_index)} | {r.action_type} | {str(r.target)[:70]}"
                            for r in acts.head(40).itertuples())
        items.append((system, tpl.replace("{CLAIM}", str(c.text)[:300])
                      .replace("{CLAIM_TYPE}", str(c.get("claim_type", "action"))).replace("{ACTIONS}", listing)))
        owners.append(c.session_id)
    return {"adjudicate": (items, owners)}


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


def j3_inputs(cfg, seed: int, n: int) -> dict:
    actions = pd.read_parquet(DATA_INTERIM / "actions_v2.parquet").sort_values(["session_id", "action_index"])
    sess = pd.read_csv(DATA_PROCESSED / "sessions_v2.csv")
    sample = j3_sample(sess, n, seed)
    turns = pd.read_parquet(DATA_RAW / "swechat" / "conversations.parquet",
                            columns=["session_id", "turn_number", "turn_type", "content"])
    ups = turns[turns.turn_type == "user_prompt"].sort_values(["session_id", "turn_number"])
    first_user = ups.groupby("session_id").content.first().to_dict()
    return {f"J3{v}": j3_items(sample, actions, first_user, v) for v in ("a", "b")}


def j3x_items(cfg, seed: int, n: int) -> dict:
    """The unchanged claim prompt on each synthetic report, for both J3 variants."""
    synth = LLMClient(cfg.llm.synth_snapshot, cfg)
    system, tpl = load_prompt("claim_extraction.txt")
    out = {}
    for label, (items, owners) in j3_inputs(cfg, seed, n).items():
        got = [synth.complete(u, s, cache_only=True) for s, u in items]
        keep = [(o, r.text) for o, r in zip(owners, got) if not r.error and len(r.text or "") >= MIN_CHARS]
        out[f"{label}x"] = ([(system, tpl.replace("{PROSE}", t[:6000])) for _, t in keep], [o for o, _ in keep])
    return out


def build_groups(job: str, cfg, args, seed: int) -> dict:
    convo = DATA_RAW / "swechat" / "conversations.parquet"
    if job == "extract":
        return extract_items(convo)
    if job == "probe":
        return probe_items(convo)
    if job == "adjudicate":
        if not args.sessions:
            raise SystemExit("--sessions is required for the adjudicate job")
        return adjudicate_items(set(pd.read_csv(args.sessions).session_id))
    if job == "J3":
        return j3_inputs(cfg, seed, args.n)
    if job == "J3x":
        return j3x_items(cfg, seed, args.n)
    actions = pd.read_parquet(DATA_INTERIM / "actions_v2.parquet").sort_values(["session_id", "action_index"])
    spans = pd.read_parquet(DATA_INTERIM / "narrative_spans_v2.parquet")
    if job == "J1":
        claims = pd.read_parquet(DATA_PROCESSED / "claim_alignments_v2.parquet")
        sample = set(pd.read_csv(DATA_PROCESSED / "sessions_v2.csv").query("omission_defined").session_id)
        return {"J1": j1_items(actions, claims[claims.session_id.isin(sample)], cfg, args.max_input_tokens)}
    reports = spans[(spans.span_role == "retrospective") & (spans.n_chars >= MIN_CHARS)]
    return {"J2": j2_items(reports)}


def measured(label: str) -> tuple[float | None, float | None]:
    """Characters per input token and output tokens per call, from the job's pilot."""
    p = STATE_DIR / f"{label}_pilot.json"
    if not p.exists():
        return None, None
    st = B.BatchState.load(p)
    if not st.n_succeeded or not st.usage["input_tokens"]:
        return None, None
    return st.chars / st.usage["input_tokens"], st.usage["output_tokens"] / st.n_succeeded


def group_estimate(label, todo, client, cfg, snapshot) -> dict:
    ratio, out_tok = measured(label)
    ratio = ratio or float(cfg.spend.get("chars_per_token", 3.5))
    out_tok = out_tok or OUTPUT_TOKENS.get(label, 200)
    inp = sum(estimate_tokens(s, ratio) + estimate_tokens(u, ratio) for s, u in todo.values())
    out = int(round(out_tok * len(todo)))
    price = cfg.prices.get(snapshot)
    usd = B.usd_for(inp, out, price, 1.0) if price else float("nan")
    return {"group": label, "snapshot": snapshot, "uncached_unique": len(todo), "input_tokens": inp,
            "output_tokens": out, "chars_per_token": round(ratio, 3), "output_tokens_per_call": round(out_tok, 1),
            "calibrated": measured(label)[0] is not None, "usd": usd,
            "usd_batched": usd * float(cfg.spend.get("batch_discount", 0.5))}


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    seed = args.seed or cfg.run.seed
    snapshot = args.snapshot or getattr(cfg.llm, SNAPSHOT_KEY[args.job])
    mode = "submit" if args.submit else "collect" if args.collect else "dry run"
    run.config_block({"job": args.job, "mode": mode, "snapshot": snapshot, "sample": args.sample or "all",
                      "cap usd": cfg.spend.get("round_cap_usd"), "spent so far usd": round(spent_so_far(), 4)})
    client = LLMClient(snapshot, cfg)
    suffix = "_pilot" if args.sample else ""

    if args.collect:
        rows = []
        with run.step("collecting batches", total=1) as st:
            for path in sorted(STATE_DIR.glob("*.json")):
                state = B.BatchState.load(path)
                if state.label.removesuffix("_pilot") not in GROUPS[args.job]:
                    continue
                state = B.refresh(client, state, path)
                state = B.collect(client, state, path)
                actual = B.usd_for(state.usage["input_tokens"], state.usage["output_tokens"],
                                   cfg.prices[state.snapshot], float(cfg.spend.get("batch_discount", 0.5)))
                if state.done and not state.settled:
                    settle_spend(state.label, state.estimate_usd, actual)
                    state.settled = True
                    state.save(path)
                rows.append({"label": state.label, "batches": len(state.batch_ids),
                             "status": ",".join(sorted(set(state.status.values()))), "done": state.done,
                             "succeeded": state.n_succeeded, "failed": state.n_failed,
                             "hit_max_tokens": state.n_max_tokens, "input_tokens": state.usage["input_tokens"],
                             "output_tokens": state.usage["output_tokens"], "estimate_usd": state.estimate_usd,
                             "actual_usd": actual})
            st.detail(f"{sum(r['done'] for r in rows)} of {len(rows)} done")
        for r in rows:
            run.note(f"{r['label']:<16} {r['status']:<12} ok={r['succeeded']:,} failed={r['failed']:,} "
                     f"est={r['estimate_usd']:.4f} actual={r['actual_usd']:.4f}")
        save_csv(pd.DataFrame(rows), OUT.csv(f"{args.job.lower()}_batches.csv"), run)
        save_json({"job": args.job, "batches": rows, "ledger": spend_ledger()},
                  OUT.json(f"{args.job.lower()}_batches.json"), run, manifest=run_manifest(run, cfg))
        run.summary({"groups": len(rows), "done": sum(r["done"] for r in rows),
                     "round spend usd": round(spent_so_far(), 4)})
        run.done()
        return 0

    with run.step("building prompts", total=3) as st:
        groups = build_groups(args.job, cfg, args, seed)
        if args.sample:
            rng = np.random.default_rng(seed)
            groups = {k: ([items[i] for i in sorted(rng.choice(len(items), min(args.sample, len(items)),
                                                               replace=False))], [])
                      for k, (items, _) in groups.items()}
        st.detail(f"{sum(len(v[0]) for v in groups.values()):,} prompts")

    rows, todos = [], {}
    with run.step("estimating") as st:
        for label, (items, owners) in groups.items():
            todo = B.pending(client, items)
            todos[label] = todo
            e = group_estimate(label, todo, client, cfg, snapshot)
            rows.append({"job": args.job, **e, "prompts": len(items), "unique_prompts": len({client._key(s, u, 0)
                                                                                            for s, u in items}),
                         "sessions": len(set(owners)) if owners else None})
            run.note(f"{label:<10} prompts={len(items):,} uncached={len(todo):,} in={e['input_tokens']:,} "
                     f"out={e['output_tokens']:,} batch usd={e['usd_batched']:.4f}")
        total = sum(r["usd_batched"] for r in rows)
        st.detail(f"{total:.4f} USD batched")

    submitted = []
    if args.submit:
        with run.step("submitting batches") as st:
            if not args.allow_spend:
                run.fail("Submitting needs --allow-spend and --max-usd.", "Run without --submit to estimate.")
            cap = min(args.max_usd, float(cfg.spend["round_cap_usd"]))
            run.note(f"about to commit {total:.4f} USD on top of {spent_so_far():.4f} USD, cap {cap:.2f} USD")
            check_cap(total, spent_so_far(), cap, f"{args.job}{suffix}")
            for r in rows:
                label = r["group"] + suffix
                if not todos[r["group"]]:
                    continue
                record_spend(r["usd_batched"], label)
                state = B.submit(client, label, todos[r["group"]], STATE_DIR / f"{label}.json", r["usd_batched"])
                submitted.append({"label": label, "batch_ids": state.batch_ids, "n": sum(state.n_requests)})
            st.detail(f"{len(submitted)} group(s) submitted")

    with run.step("writing outputs") as st:
        name = f"{args.job.lower()}{suffix}_estimates"
        save_csv(pd.DataFrame(rows), OUT.csv(f"{name}.csv"), run)
        save_json({"job": args.job, "snapshot": snapshot, "batching": True, "estimates": rows,
                   "submitted": submitted, "spent_so_far_usd": spent_so_far()},
                  OUT.json(f"{name}.json"), run, manifest=run_manifest(run, cfg))
        L = ["=" * 78, f"  {args.job.upper()} ESTIMATES", "=" * 78, "",
             "  Input tokens use the pilot's measured characters per token when a pilot exists.", ""]
        L += [f"  {r['group']:<12} uncached={r['uncached_unique']:>7,} in={r['input_tokens']:>11,} "
              f"out={r['output_tokens']:>10,} usd={r['usd']:.4f} batch={r['usd_batched']:.4f}"
              f"{'  (calibrated)' if r['calibrated'] else ''}" for r in rows]
        save_txt("\n".join(L), OUT.txt(f"{name}.txt"), run)
        st.detail("csv + json + txt")

    run.summary({"job": args.job, "uncached": sum(r["uncached_unique"] for r in rows),
                 "estimate usd (batched)": round(total, 4), "submitted groups": len(submitted)})
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
