#!/usr/bin/env python
"""Downloads the primary corpus and reports observed counts."""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.config import load_config                              # noqa: E402
from src.fetch_utils import (                                   # noqa: E402
    clone_repo, count_parquet_rows, download_hf, file_records, plan_download, read_env,
)
from src.io_utils import run_manifest, save_csv, save_json, save_txt  # noqa: E402
from src.logging_utils import fmt_int, start_run                # noqa: E402
from src.paths import DATA_RAW, Outputs, human_size, rel        # noqa: E402

OUT = Outputs(__file__)

# The six tables, and why each is here. Anything not listed is not downloaded.
SWECHAT_TABLES = {
    "conversations.parquet": "every turn: prompts, responses, thinking, tool calls",
    "sessions.parquet": "session-level covariates and outcome signals",
    "session_logs.parquet": "transcript pointers and per-session context text",
    "checkpoints.parquet": "links sessions to commits",
    "commits.parquet": "diffs, file states, human/agent attribution",
    "repositories.parquet": "repository metadata",
}
TRANSCRIPT_PATTERN = "transcripts/*.jsonl"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true",
                    help="print the download plan and exit without fetching")
    ap.add_argument("--with-transcripts", action="store_true",
                    help="also fetch the 9.7 GB of raw transcript JSONL "
                         "(redundant with conversations.parquet)")
    ap.add_argument("--skip-swebench", action="store_true")
    return ap.parse_args()


def fetch_swechat(cfg, run, args, token) -> dict:
    corpus = cfg.corpus("swechat")
    patterns = list(SWECHAT_TABLES)
    if args.with_transcripts:
        patterns.append(TRANSCRIPT_PATTERN)

    res: dict = {"corpus": "swechat", "id": corpus.id, "licence": corpus.licence,
                 "requested_revision": corpus.revision}
    plan = plan_download(corpus.id, corpus.revision, patterns, token)
    res["resolved_revision"] = plan.revision
    res["plan"] = plan.as_dict()
    plan.print_to(run)

    if not corpus.is_pinned:
        run.warn(f"swechat revision '{corpus.revision}' is a branch, not a commit SHA. "
                 f"Resolved to {plan.revision[:12]} \u2014 write that into corpora.yaml now.")
    if args.dry_run:
        res["downloaded"] = False
        return res

    dest = DATA_RAW / "swechat"
    download_hf(corpus.id, plan.revision, patterns, dest, token)
    res["downloaded"] = True
    res["path"] = rel(dest)

    # observed counts, table by table
    observed = {}
    for table in SWECHAT_TABLES:
        p = dest / table
        if p.exists():
            observed[table] = {"rows": count_parquet_rows(p), "bytes": p.stat().st_size}
    if args.with_transcripts:
        tdir = dest / "transcripts"
        observed["transcripts/"] = {"files": len(list(tdir.glob("*.jsonl"))) if tdir.exists() else 0}
    res["observed"] = observed
    res["files"] = file_records(dest)
    return res


def fetch_swebench(cfg, run, args) -> dict:
    corpus = cfg.corpus("swebench_experiments")
    res: dict = {"corpus": "swebench_experiments", "id": corpus.id,
                 "licence": corpus.licence, "requested_revision": corpus.revision}
    if args.dry_run:
        res["downloaded"] = False
        return res

    dest = DATA_RAW / "swebench"
    out = clone_repo(corpus.id, dest)
    res.update(out)
    if not out.get("ok"):
        run.warn(f"clone failed: {out.get('error')}")
        return res
    res["resolved_revision"] = out["sha"]
    res["path"] = rel(dest)

    coverage = []
    for split in corpus.extra.get("splits", []) or []:
        sdir = dest / "evaluation" / split
        if not sdir.is_dir():
            continue
        subs = sorted([d for d in sdir.iterdir() if d.is_dir()])
        with_trajs = [d for d in subs if (d / "trajs").is_dir()
                      and any((d / "trajs").iterdir())]
        coverage.append({
            "split": split,
            "submissions": len(subs),
            "with_populated_trajs": len(with_trajs),
            "coverage_pct": round(100 * len(with_trajs) / len(subs), 1) if subs else 0.0,
            "newest_with_trajs": with_trajs[-1].name if with_trajs else None,
        })
    res["trajs_coverage"] = coverage
    return res


def build_txt(results: list[dict], args) -> str:
    W = 78
    L = ["=" * W, "  PRIMARY CORPORA FETCH REPORT",
         "  narrative-layer-agents", "=" * W, ""]
    if args.dry_run:
        L += ["  DRY RUN \u2014 nothing was downloaded.", ""]

    for r in results:
        L += ["-" * W, f"{r['corpus'].upper()}", "-" * W]
        L.append(f"  id                  {r['id']}")
        L.append(f"  licence             {r['licence']}")
        L.append(f"  requested revision  {r.get('requested_revision')}")
        L.append(f"  resolved revision   {r.get('resolved_revision')}")
        if r.get("requested_revision") != r.get("resolved_revision") and r.get("resolved_revision"):
            L.append("  NB: the requested revision was a branch. Write the resolved SHA into")
            L.append("      config/corpora.yaml so this download is reproducible.")

        plan = r.get("plan")
        if plan:
            L.append(f"  plan                {plan['n_files']} file(s), "
                     f"{plan['bytes'] / 1e9:.2f} GB")
            L.append(f"  deliberately skipped {plan['skipped_files']:,} file(s), "
                     f"{plan['skipped_bytes'] / 1e9:.2f} GB")

        obs = r.get("observed")
        if obs:
            L.append("")
            L.append("  OBSERVED COUNTS (report these in the paper, not the source paper's)")
            pad = max(len(k) for k in obs)
            for table, d in obs.items():
                if "rows" in d:
                    L.append(f"    {table:<{pad}}  {fmt_int(d['rows']):>12} rows   "
                             f"{d['bytes'] / 1e6:8.1f} MB")
                else:
                    L.append(f"    {table:<{pad}}  {fmt_int(d.get('files')):>12} files")

        cov = r.get("trajs_coverage")
        if cov is not None:
            L.append("")
            L.append("  TRAJECTORY COVERAGE PER SPLIT")
            L.append("    Mandatory since 2024-07-29 is not the same as present.")
            for c in cov:
                L.append(f"    {c['split']:<14} {c['with_populated_trajs']:>4} of "
                         f"{c['submissions']:>4} submissions have populated trajs/  "
                         f"({c['coverage_pct']}%)")
            poor = [c for c in cov if c["coverage_pct"] < 50]
            if poor:
                L.append("")
                L.append("    Coverage below 50% on: " + ", ".join(c["split"] for c in poor))
                L.append("    Per the risk register: drop the generational comparison and")
                L.append("    keep the main analysis rather than fighting this.")
        L.append("")

    L += ["-" * W, "NEXT STEP", "-" * W]
    if args.dry_run:
        L.append("  Re-run without --dry-run to fetch.")
    else:
        L.append("  python data_collection/02_fetch_replication_corpora.py")
    L += ["", "=" * W]
    return "\n".join(L)


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    token = read_env("HF_TOKEN")

    run.config_block({
        "mode": "DRY RUN (no downloads)" if args.dry_run else "fetch",
        "HF_TOKEN": "found" if token else "NOT FOUND",
        "swechat tables": len(SWECHAT_TABLES),
        "raw transcripts": "yes (+9.7 GB)" if args.with_transcripts else "skipped (redundant)",
        "destination": rel(DATA_RAW),
    })

    results = []
    with run.step("swe-chat: plan and fetch", total=2 if args.skip_swebench else 3) as st:
        r = fetch_swechat(cfg, run, args, token)
        results.append(r)
        obs = r.get("observed") or {}
        conv = (obs.get("conversations.parquet") or {}).get("rows")
        st.detail(f"{fmt_int(conv)} turns" if conv else
                  ("planned only" if args.dry_run else "fetched"))

    if not args.skip_swebench:
        with run.step("swe-bench: clone and check trajs/") as st:
            r = fetch_swebench(cfg, run, args)
            results.append(r)
            cov = r.get("trajs_coverage") or []
            st.detail(f"{sum(c['with_populated_trajs'] for c in cov)} submissions with trajs"
                      if cov else ("skipped (dry run)" if args.dry_run else "cloned"))

    with run.step("writing manifests") as st:
        man = run_manifest(run, cfg)
        rows = []
        for r in results:
            for table, d in (r.get("observed") or {}).items():
                rows.append({"corpus": r["corpus"], "table": table,
                             "rows": d.get("rows"), "files": d.get("files"),
                             "bytes": d.get("bytes")})
        cov_rows = [{**c, "corpus": r["corpus"]}
                    for r in results for c in (r.get("trajs_coverage") or [])]
        if cov_rows:
            save_csv(cov_rows, OUT.csv("swebench_submission_coverage.csv"), run)
        if rows:
            save_csv(rows, OUT.csv("swechat_observed_counts.csv"), run)
        save_json({"results": results}, OUT.json("primary_manifest.json"), run, manifest=man)
        save_txt(build_txt(results, args), OUT.txt("primary_fetch_report.txt"), run)
        st.detail("csv + json + txt")

    obs = (results[0].get("observed") or {})
    run.summary({
        "swechat sessions": (obs.get("sessions.parquet") or {}).get("rows", "n/a"),
        "swechat turns": (obs.get("conversations.parquet") or {}).get("rows", "n/a"),
        "swechat commits": (obs.get("commits.parquet") or {}).get("rows", "n/a"),
        "resolved revision": str(results[0].get("resolved_revision"))[:12],
        "mode": "dry run" if args.dry_run else "downloaded",
    })
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
