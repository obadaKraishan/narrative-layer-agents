#!/usr/bin/env python
"""Downloads the replication corpora, text only."""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.config import load_config                              # noqa: E402
from src.fetch_utils import (                                   # noqa: E402
    clone_repo, count_jsonl_lines, download_hf, file_records, human_bytes,
    plan_download, read_env,
)
from src.io_utils import run_manifest, save_csv, save_json, save_txt  # noqa: E402
from src.logging_utils import fmt_int, start_run                # noqa: E402
from src.paths import DATA_RAW, Outputs, rel                    # noqa: E402

OUT = Outputs(__file__)

# What to pull from each corpus, and where it lands. Narration only.
FETCH_SPEC = {
    "agentnet": {
        "dest": "agentnet",
        "patterns": ["*.jsonl", "README.md"],
        "note": "narration lives in agentnet_*.jsonl; image archives are skipped",
    },
    "gui_odyssey": {
        "dest": "gui",
        "patterns": ["*.json", "annotations/*.json", "README.md"],
        "note": "annotations only; 66 GB of screenshots are skipped",
    },
    "webarena": {"dest": "webarena", "kind": "git",
                 "note": "human annotator trajectories, 170 tasks"},
    "visualwebarena": {"dest": "visualwebarena", "kind": "git",
                       "note": "human annotator trajectories, 233 tasks"},
}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true",
                    help="print the download plan and exit without fetching")
    ap.add_argument("--only", nargs="*", metavar="KEY",
                    help="restrict to these corpus keys")
    return ap.parse_args()


def fetch_one(corpus, spec, run, args, token) -> dict:
    res: dict = {"corpus": corpus.key, "id": corpus.id, "role": corpus.role,
                 "licence": corpus.licence, "requested_revision": corpus.revision,
                 "note": spec.get("note", "")}
    dest = DATA_RAW / spec["dest"]

    if spec.get("kind") == "git":
        if args.dry_run:
            res["downloaded"] = False
            return res
        out = clone_repo(corpus.id, dest)
        res.update(out)
        res["resolved_revision"] = out.get("sha")
        if out.get("ok"):
            res["files"] = file_records(dest, "**/*.json")[:200]
            res["n_files"] = len(res["files"])
        return res

    plan = plan_download(corpus.id, corpus.revision, spec["patterns"], token)
    res["resolved_revision"] = plan.revision
    res["plan"] = plan.as_dict()
    plan.print_to(run)
    if not corpus.is_pinned:
        run.warn(f"{corpus.key} revision '{corpus.revision}' is a branch. "
                 f"Resolved to {plan.revision[:12]} \u2014 pin it in corpora.yaml.")
    if args.dry_run:
        res["downloaded"] = False
        return res

    download_hf(corpus.id, plan.revision, spec["patterns"], dest, token)
    res["downloaded"] = True
    res["path"] = rel(dest)
    observed = {}
    for p in sorted(dest.rglob("*.jsonl")):
        observed[rel(p)] = {"lines": count_jsonl_lines(p), "bytes": p.stat().st_size}
    for p in sorted(dest.glob("*.json")):
        observed[rel(p)] = {"bytes": p.stat().st_size}
    res["observed"] = observed
    res["n_files"] = len(file_records(dest))
    return res


def build_txt(results: list[dict], skipped: list[dict], args) -> str:
    W = 78
    L = ["=" * W, "  REPLICATION CORPORA FETCH REPORT", "  narrative-layer-agents",
         "=" * W, ""]
    if args.dry_run:
        L += ["  DRY RUN \u2014 nothing was downloaded.", ""]

    for r in results:
        L += ["-" * W, f"{r['corpus'].upper()}  ({r['role']})", "-" * W]
        L.append(f"  id                  {r['id']}")
        L.append(f"  licence             {r['licence']}")
        L.append(f"  resolved revision   {r.get('resolved_revision')}")
        if r.get("note"):
            L.append(f"  note                {r['note']}")
        plan = r.get("plan")
        if plan:
            L.append(f"  plan                {plan['n_files']:,} file(s), "
                     f"{human_bytes(plan['bytes'])}")
            L.append(f"  skipped             {plan['skipped_files']:,} file(s), "
                     f"{human_bytes(plan['skipped_bytes'])}  (images and archives)")
        obs = r.get("observed") or {}
        if obs:
            L.append("")
            L.append("  OBSERVED COUNTS")
            for f, d in list(obs.items())[:10]:
                if d.get("lines") is not None:
                    L.append(f"    {fmt_int(d['lines']):>10} lines  "
                             f"{human_bytes(d['bytes']):>9}  {f}")
                else:
                    L.append(f"    {'':>10}        {human_bytes(d['bytes']):>9}  {f}")
        L.append("")

    if skipped:
        L += ["-" * W, "SKIPPED (enabled: false in corpora.yaml)", "-" * W]
        for s in skipped:
            L.append(f"  {s['corpus']}: {s.get('reason', 'disabled')}")
        L.append("")
        L.append("  Recorded here so the decision travels with the provenance.")
        L.append("  Scope the generalisation claim in the paper to the corpora above.")
        L.append("")

    L += ["-" * W, "NEXT STEP", "-" * W,
          "  python data_collection/03_build_corpus_manifest.py", "", "=" * W]
    return "\n".join(L)


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    token = read_env("HF_TOKEN")

    wanted = [k for k in FETCH_SPEC if (not args.only or k in args.only)]
    todo = [cfg.corpus(k) for k in wanted if cfg.corpus(k).enabled]
    skipped = [{"corpus": k, "reason": "enabled: false in corpora.yaml"}
               for k in wanted if not cfg.corpus(k).enabled]

    run.config_block({
        "mode": "DRY RUN (no downloads)" if args.dry_run else "fetch",
        "HF_TOKEN": "found" if token else "NOT FOUND",
        "corpora to fetch": ", ".join(c.key for c in todo) or "none",
        "corpora skipped": ", ".join(s["corpus"] for s in skipped) or "none",
        "image patterns": "refused unconditionally",
    })

    results = []
    if not todo:
        run.warn("Every replication corpus is disabled. The robustness section "
                 "in the paper will have nothing to report.")
    for i, corpus in enumerate(todo):
        with run.step(f"{corpus.key}", total=len(todo) + 1 if i == 0 else None) as st:
            spec = FETCH_SPEC[corpus.key]
            r = fetch_one(corpus, spec, run, args, token)
            results.append(r)
            if r.get("plan"):
                st.detail(f"{human_bytes(r['plan']['bytes'])} planned")
            else:
                st.detail("cloned" if r.get("ok") else "skipped")

    with run.step("writing manifests") as st:
        man = run_manifest(run, cfg)
        rows = [{"corpus": r["corpus"], "file": f, "lines": d.get("lines"),
                 "bytes": d.get("bytes")}
                for r in results for f, d in (r.get("observed") or {}).items()]
        if rows:
            save_csv(rows, OUT.csv("replication_observed_counts.csv"), run)
        save_json({"results": results, "skipped": skipped},
                  OUT.json("replication_manifest.json"), run, manifest=man)
        save_txt(build_txt(results, skipped, args),
                 OUT.txt("replication_fetch_report.txt"), run)
        st.detail("json + txt")

    planned = sum((r.get("plan") or {}).get("bytes", 0) for r in results)
    avoided = sum((r.get("plan") or {}).get("skipped_bytes", 0) for r in results)
    run.summary({
        "corpora fetched": len(results),
        "corpora skipped": len(skipped),
        "download size": human_bytes(planned),
        "media avoided": human_bytes(avoided),
        "mode": "dry run" if args.dry_run else "downloaded",
    })
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
