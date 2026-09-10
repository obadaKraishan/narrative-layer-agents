#!/usr/bin/env python
"""Merges the fetch manifests into one provenance record and audits it."""

from __future__ import annotations

import datetime as dt
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.config import load_config                              # noqa: E402
from src.fetch_utils import (                                   # noqa: E402
    count_jsonl_lines, count_parquet_rows, human_bytes,
)
from src.io_utils import (                                      # noqa: E402
    read_json, run_manifest, save_csv, save_json, save_txt, sha256_file,
)
from src.logging_utils import fmt_int, start_run                # noqa: E402
from src.paths import DATA_RAW, Outputs, REPO_ROOT, rel         # noqa: E402

OUT = Outputs(__file__)

SOURCE_MANIFESTS = [
    REPO_ROOT / "data_collection/outputs/json/primary_manifest.json",
    REPO_ROOT / "data_collection/outputs/json/replication_manifest.json",
]

HASH_LIMIT_BYTES = 200 * 1024 * 1024


def load_manifests(run) -> list[dict]:
    entries = []
    for path in SOURCE_MANIFESTS:
        if not path.exists():
            run.warn(f"{rel(path)} not found \u2014 run the fetch script that writes it")
            continue
        data = read_json(path)
        for r in data.get("results", []):
            entries.append(r)
        for s in data.get("skipped", []):
            entries.append({"corpus": s["corpus"], "skipped": True,
                            "reason": s.get("reason")})
    return entries


def rows_for(entry: dict, cfg, run) -> list[dict]:
    """One row per file actually on disk for this corpus."""
    key = entry.get("corpus")
    if entry.get("skipped"):
        return [{"corpus": key, "status": "skipped", "reason": entry.get("reason"),
                 "file": None, "bytes": None, "rows": None, "sha256": None,
                 "licence": None, "revision": None, "source": None}]
    try:
        corpus = cfg.corpus(key)
        licence, source = corpus.licence, corpus.id
    except Exception:
        licence = source = None

    path = entry.get("path")
    root = (REPO_ROOT / path) if path else None
    if not root or not root.exists():
        return [{"corpus": key, "status": "not_downloaded", "reason": None,
                 "file": None, "bytes": None, "rows": None, "sha256": None,
                 "licence": licence, "revision": entry.get("resolved_revision"),
                 "source": source}]

    out = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or ".git" in p.parts or ".cache" in p.parts:
            continue
        size = p.stat().st_size
        n_rows = None
        if p.suffix == ".parquet":
            n_rows = count_parquet_rows(p)
        elif p.suffix == ".jsonl" and size < 500 * 1024 * 1024:
            n_rows = count_jsonl_lines(p)
        out.append({
            "corpus": key, "status": "present", "reason": None,
            "file": rel(p), "bytes": size, "rows": n_rows,
            "sha256": sha256_file(p)[:16] if size <= HASH_LIMIT_BYTES else None,
            "licence": licence, "revision": entry.get("resolved_revision"),
            "source": source,
        })
    return out


def audit(entries: list[dict], rows: list[dict], cfg) -> list[str]:
    problems = []
    for c in cfg.enabled_corpora:
        if not c.is_pinned:
            problems.append(
                f"{c.key}: corpora.yaml still says revision '{c.revision}'. A branch "
                f"moves. Write the resolved SHA from the fetch report into corpora.yaml.")
    accounted = {r["file"] for r in rows if r.get("file")}
    if DATA_RAW.exists():
        for p in DATA_RAW.rglob("*"):
            if (p.is_file() and ".git" not in p.parts and ".cache" not in p.parts
                    and p.name != ".gitkeep"):
                if rel(p) not in accounted:
                    problems.append(f"unaccounted file on disk: {rel(p)}")
    downloaded = {e.get("corpus") for e in entries if e.get("downloaded") or e.get("ok")}
    for c in cfg.enabled_corpora:
        if c.key not in downloaded:
            problems.append(f"{c.key}: enabled in corpora.yaml but never fetched.")
    return problems[:40]


def build_txt(rows: list[dict], entries: list[dict], problems: list[str], cfg) -> str:
    W = 78
    L = ["=" * W, "  CORPUS MANIFEST", "  narrative-layer-agents \u2014 the provenance "
         "record the paper cites", "=" * W, "",
         f"  generated {dt.datetime.now():%Y-%m-%d %H:%M:%S}", ""]

    by_corpus: dict[str, list[dict]] = {}
    for r in rows:
        by_corpus.setdefault(r["corpus"], []).append(r)

    L += ["-" * W, "SUMMARY", "-" * W]
    total_bytes = sum(r["bytes"] or 0 for r in rows)
    L.append(f"  {len(by_corpus)} corpora, {sum(1 for r in rows if r.get('file')):,} files, "
             f"{human_bytes(total_bytes)} on disk")
    L.append("")
    for key, rs in by_corpus.items():
        present = [r for r in rs if r["status"] == "present"]
        if not present:
            L.append(f"  {key:<22} {rs[0]['status']}"
                     + (f"  ({rs[0].get('reason')})" if rs[0].get("reason") else ""))
            continue
        L.append(f"  {key:<22} {len(present):>4} files  "
                 f"{human_bytes(sum(r['bytes'] or 0 for r in present)):>9}  "
                 f"{present[0].get('licence')}")
    L.append("")

    L += ["-" * W, "CITEABLE PROVENANCE (paste into the Method section)", "-" * W]
    for key, rs in by_corpus.items():
        present = [r for r in rs if r["status"] == "present"]
        if not present:
            continue
        r0 = present[0]
        L.append(f"  {key}")
        L.append(f"    source    {r0.get('source')}")
        L.append(f"    licence   {r0.get('licence')}")
        L.append(f"    revision  {r0.get('revision')}")
        counted = [r for r in present if r.get("rows")]
        for r in sorted(counted, key=lambda x: -(x["rows"] or 0))[:6]:
            L.append(f"    {fmt_int(r['rows']):>12} rows   "
                     f"{pathlib.Path(r['file']).name}")
        L.append("")

    L += ["-" * W, "REPRODUCIBILITY AUDIT", "-" * W]
    if problems:
        for p in problems:
            L.append(f"  - {p}")
        L.append("")
        L.append("  Every item above is something a replicator would hit. Fix the")
        L.append("  revision pins first; they are one edit each and they are the")
        L.append("  difference between a reproducible study and a plausible one.")
    else:
        L.append("  No problems found. Every enabled corpus is present, pinned to a")
        L.append("  commit SHA, and fully accounted for.")
    L += ["", "-" * W, "NEXT STEP", "-" * W,
          "  python data_processing/01_canonicalize_actions.py", "", "=" * W]
    return "\n".join(L)


def main() -> int:
    cfg = load_config()
    run = start_run(__file__, cfg)
    run.config_block({"source manifests": len(SOURCE_MANIFESTS),
                      "data root": rel(DATA_RAW),
                      "hash limit": human_bytes(HASH_LIMIT_BYTES)})

    with run.step("loading fetch manifests", total=4) as st:
        entries = load_manifests(run)
        st.detail(f"{len(entries)} corpus entr(y/ies)")

    with run.step("inventorying files on disk") as st:
        rows: list[dict] = []
        for e in entries:
            rows.extend(rows_for(e, cfg, run))
        st.detail(f"{sum(1 for r in rows if r.get('file')):,} files")

    with run.step("auditing reproducibility") as st:
        problems = audit(entries, rows, cfg)
        st.detail(f"{len(problems)} problem(s)")

    with run.step("writing manifest") as st:
        man = run_manifest(run, cfg)
        save_csv(rows, OUT.csv("corpus_manifest.csv"), run)
        save_json({"rows": rows, "problems": problems},
                  OUT.json("corpus_manifest.json"), run, manifest=man)
        save_txt(build_txt(rows, entries, problems, cfg),
                 OUT.txt("corpus_summary.txt"), run)
        st.detail("csv + json + txt")

    for p in problems[:6]:
        run.warn(p)

    present = [r for r in rows if r["status"] == "present"]
    run.summary({
        "corpora": len({r["corpus"] for r in rows}),
        "files on disk": len(present),
        "total size": human_bytes(sum(r["bytes"] or 0 for r in present)),
        "audit problems": len(problems),
    })
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
