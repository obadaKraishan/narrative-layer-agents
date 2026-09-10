#!/usr/bin/env python
"""Probes every enabled corpus for reachability, size and agent narration. Downloads nothing."""

from __future__ import annotations

import json
import pathlib
import re
import sys
import urllib.error
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.config import load_config                        # noqa: E402
from src.io_utils import run_manifest, save_csv, save_json, save_txt  # noqa: E402
from src.logging_utils import start_run                   # noqa: E402
from src.paths import CORPORA_FILE, ENV_FILE, Outputs, rel  # noqa: E402

OUT = Outputs(__file__)

UA = "narrative-layer-agents/1.0 (academic research)"
TIMEOUT = 45

MEDIA_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".svg",
             ".mp4", ".avi", ".mov", ".mkv", ".wav", ".mp3",
             ".zip", ".tar", ".gz", ".7z", ".rar"}

STRUCTURED_EXT = {".parquet", ".arrow", ".h5", ".hdf5", ".npz", ".npy", ".pt", ".bin"}


def _classify(name: str) -> str:
    """'media', 'structured', or 'text'."""
    low = name.lower()
    if any(low.endswith(e) for e in MEDIA_EXT):
        return "media"
    # split archives: images.z01, part.001, data.tar.gz.aa
    if re.search(r"\.(z\d{2}|\d{3}|[a-z]{2})$", low) and re.search(
            r"(image|screenshot|video|archive|\.zip|\.tar|\.7z)", low):
        return "media"
    if any(low.endswith(e) for e in STRUCTURED_EXT):
        return "structured"
    return "text"

NARRATIVE_MIN_CHARS = 60
MIN_ALPHA_RATIO = 0.55        # "[(865, 476), (863, 477)]" is 191 chars and not prose
MIN_WORD_COUNT = 8

INSTRUCTION_FIELDS = {
    "instruction", "task", "task_info", "meta_task", "goal", "query", "prompt",
    "intent", "description", "objective", "question", "problem_statement",
}
# Field names that typically hold agent-authored narration.
NARRATION_HINTS = {
    "thought", "reasoning", "plan", "response", "message", "content", "output",
    "summary", "report", "rationale", "explanation", "assistant", "completion",
    "trajectory", "action_desc", "observation",
}


def _is_prose(s: str) -> bool:
    """Free-text English, not a serialised coordinate list or an id."""
    if len(s) < NARRATIVE_MIN_CHARS:
        return False
    alpha = sum(ch.isalpha() or ch.isspace() for ch in s) / len(s)
    if alpha < MIN_ALPHA_RATIO:
        return False
    return sum(1 for w in s.split() if any(ch.isalpha() for ch in w)) >= MIN_WORD_COUNT


def _field_role(path: str) -> str:
    """'instruction', 'narration', or 'unknown' from the field path."""
    parts = {p.lower() for seg in path.split(".") for p in seg.split("_") if p}
    parts |= {seg.lower() for seg in path.split(".")}
    if parts & NARRATION_HINTS:
        return "narration"
    if parts & INSTRUCTION_FIELDS:
        return "instruction"
    return "unknown"


# http

def _get(url: str, token: str | None = None, raw: bool = False):
    """Returns (status, payload). Never raises."""
    headers = {"User-Agent": UA}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            body = r.read()
            if raw:
                return r.status, body
            return r.status, json.loads(body.decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")[:300]
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def _read_env(key: str) -> str | None:
    if not ENV_FILE.exists():
        return None
    for line in ENV_FILE.read_text().splitlines():
        line = line.split("#")[0].strip()
        if line.startswith(f"{key}="):
            return line.partition("=")[2].strip().strip("\"'") or None
    return None


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


# narrative probe

def _walk_strings(obj, depth: int = 0):
    """Yield (path, string) for every string in a nested structure."""
    if depth > 6:
        return
    if isinstance(obj, str):
        yield ("", obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            for p, s in _walk_strings(v, depth + 1):
                yield (f"{k}.{p}".rstrip("."), s)
    elif isinstance(obj, (list, tuple)):
        for v in obj[:5]:
            for p, s in _walk_strings(v, depth + 1):
                yield (f"[].{p}".rstrip("."), s)


def narrative_probe(sample) -> dict:
    """Does this record contain agent-authored prose, or only a task and actions?

    Two questions, not one. Is there free prose at all? And is that prose
    authored BY the agent, or is it the task handed TO the agent? A corpus of
    human demonstrations has an instruction and an action log and no narrative
    layer, and would be unusable for RQ1 to RQ3 however fluent its English.
    """
    found = [(p, s) for p, s in _walk_strings(sample) if _is_prose(s)]
    found.sort(key=lambda t: -len(t[1]))
    fields = [{"field": p or "(root)", "role": _field_role(p), "chars": len(s),
               "excerpt": s[:110].replace("\n", " ")} for p, s in found[:6]]
    narration = [f for f in fields if f["role"] == "narration"]
    instruction_only = bool(fields) and not narration and all(
        f["role"] in ("instruction", "unknown") for f in fields)
    return {
        "has_prose_fields": bool(found),
        "has_agent_narration": bool(narration),
        "instruction_only": instruction_only,
        "n_prose_fields": len(found),
        "longest_chars": len(found[0][1]) if found else 0,
        "prose_fields": fields,
    }


# per-kind probes

def probe_huggingface(corpus, token: str | None) -> dict:
    res: dict = {"key": corpus.key, "kind": corpus.kind, "id": corpus.id,
                 "role": corpus.role, "licence": corpus.licence}
    status, meta = _get(f"https://huggingface.co/api/datasets/{corpus.id}", token)
    res["http_status"] = status
    if status != 200 or not isinstance(meta, dict):
        res["reachable"] = False
        res["error"] = str(meta)[:200]
        return res

    res["reachable"] = True
    res["gated"] = meta.get("gated", False)
    res["last_modified"] = meta.get("lastModified")
    res["head_sha"] = meta.get("sha")
    res["downloads"] = meta.get("downloads")

    # file inventory with sizes, split text vs media
    s2, blobs = _get(f"https://huggingface.co/api/datasets/{corpus.id}?blobs=true", token)
    text_files: list[tuple[str, int]] = []
    if s2 == 200 and isinstance(blobs, dict):
        sib = blobs.get("siblings", [])
        total = media = structured = 0
        for f in sib:
            size = f.get("size") or 0
            name = f.get("rfilename", "")
            total += size
            kind = _classify(name)
            if kind == "media":
                media += size
            elif kind == "structured":
                structured += size
                text_files.append((name, size))
            else:
                text_files.append((name, size))
        res["n_files"] = len(sib)
        res["total_bytes"] = total
        res["media_bytes"] = media
        res["structured_bytes"] = structured
        res["text_bytes"] = total - media - structured
        res["largest_text_files"] = [
            {"file": n, "bytes": s} for n, s in sorted(text_files, key=lambda t: -t[1])[:5]]

    # gate: can we actually read rows?
    s3, splits = _get(f"https://datasets-server.huggingface.co/splits?dataset={corpus.id}", token)
    res["rows_readable"] = (s3 == 200)
    res["splits_status"] = s3
    if s3 == 200 and isinstance(splits, dict):
        all_splits = [f"{x.get('config')}/{x.get('split')}" for x in splits.get("splits", [])]
        res["splits"] = all_splits[:8]
        res["n_splits"] = len(all_splits)
    elif s3 in (401, 403):
        res["gate_message"] = ("credentials did not clear the gate"
                               if token else "no HF_TOKEN found")

    # -- narrative probe ------------------------------------------------
    if res.get("rows_readable") and res.get("splits"):
        best = None
        for cfg_split in res["splits"][:6]:
            conf, _, split = cfg_split.partition("/")
            s5, fr = _get("https://datasets-server.huggingface.co/first-rows"
                          f"?dataset={corpus.id}&config={conf}&split={split}", token)
            if s5 != 200 or not isinstance(fr, dict) or not fr.get("rows"):
                continue
            # scan a few rows: row 0 can be an outlier
            for row in fr["rows"][:3]:
                sample = row.get("row", {})
                nar = narrative_probe(sample)
                nar["probed_file"] = f"first-rows {cfg_split}"
                nar["available_fields"] = list(sample.keys())[:20]
                if nar.get("has_agent_narration"):
                    best = nar
                    break
                if best is None or nar["longest_chars"] > best.get("longest_chars", 0):
                    best = nar
            if best and best.get("has_agent_narration"):
                break
        if best:
            best["splits_examined"] = res["splits"][:6]
            res["narrative"] = best
            return res

    # Fallback: sample the smallest informative loose text file.
    candidates = [(n, s) for n, s in text_files
                  if n.endswith((".json", ".jsonl")) and 2_000 < s < 3_000_000
                  and "config" not in n.lower() and "readme" not in n.lower()]
    if not candidates:
        res["narrative"] = {"error": "no sampleable .json/.jsonl file in the repository; "
                                     "probe the parquet rows manually before relying on this corpus"}
    if candidates:
        name, _ = min(candidates, key=lambda t: t[1])
        url = f"https://huggingface.co/datasets/{corpus.id}/resolve/{corpus.revision}/{name}"
        s4, body = _get(url, token, raw=True)
        if s4 != 200:
            res["narrative"] = {"error": f"could not fetch {name} (HTTP {s4})"}
        else:
            try:
                sample = json.loads(body.decode("utf-8", "replace").splitlines()[0]
                                    if name.endswith(".jsonl")
                                    else body.decode("utf-8", "replace"))
                res["narrative"] = narrative_probe(sample)
                res["narrative"]["probed_file"] = name
            except Exception as e:
                res["narrative"] = {"error": f"could not parse {name}: {e}"}
    return res


def probe_git_repo(corpus, token: str | None) -> dict:
    res: dict = {"key": corpus.key, "kind": corpus.kind, "id": corpus.id,
                 "role": corpus.role, "licence": corpus.licence}
    owner_repo = corpus.id.rstrip("/").removeprefix("https://github.com/")
    gh_token = _read_env("GITHUB_TOKEN")
    status, meta = _get(f"https://api.github.com/repos/{owner_repo}", gh_token)
    res["http_status"] = status
    if status == 403 and "rate limit" in str(meta).lower():
        res["reachable"] = None
        res["rate_limited"] = True
        res["error"] = ("GitHub API rate limit reached (60/hour unauthenticated). "
                        "The repository itself is public and clonable.")
        return res
    if status != 200 or not isinstance(meta, dict):
        res["reachable"] = False
        res["error"] = str(meta)[:200]
        return res
    res["reachable"] = True
    res["gated"] = False
    res["rows_readable"] = True
    res["total_bytes"] = int(meta.get("size", 0)) * 1024      # GitHub reports KB
    res["text_bytes"] = res["total_bytes"]
    res["media_bytes"] = 0
    res["head_sha"] = meta.get("default_branch")
    res["last_modified"] = meta.get("pushed_at")

    # traces being required does not mean they are present
    for split in corpus.extra.get("splits", []) or []:
        s, listing = _get(f"https://api.github.com/repos/{owner_repo}/contents/evaluation/{split}")
        if s == 200 and isinstance(listing, list):
            subs = [x["name"] for x in listing if x.get("type") == "dir"]
            res.setdefault("splits_detail", {})[split] = {"submissions": len(subs)}
            # spot-check the most recent submission for a populated trajs/
            if subs and corpus.extra.get("require_populated_trajs"):
                newest = sorted(subs)[-1]
                s2, inner = _get(
                    f"https://api.github.com/repos/{owner_repo}/contents/"
                    f"evaluation/{split}/{newest}")
                names = [x["name"] for x in inner] if s2 == 200 and isinstance(inner, list) else []
                res["splits_detail"][split]["newest_submission"] = newest
                res["splits_detail"][split]["has_trajs_dir"] = "trajs" in names
                res["splits_detail"][split]["contents"] = names[:8]
    res["splits"] = list((res.get("splits_detail") or {}).keys())
    return res


# verdicts

def verdict(res: dict) -> tuple[str, str]:
    """(status, one-line reason)."""
    if res.get("rate_limited"):
        return "WARN", "GitHub API rate limited; repo is public, re-run in an hour"
    if not res.get("reachable"):
        return "BLOCK", f"unreachable (HTTP {res.get('http_status')})"
    if res.get("gated") and not res.get("rows_readable"):
        return "BLOCK", res.get("gate_message", "gated and not readable")
    nar = res.get("narrative") or {}
    if nar.get("has_prose_fields") is False:
        return "WARN", "reachable, but the sampled record contains NO prose at all"
    if nar.get("instruction_only"):
        return "WARN", "reachable, but prose is the TASK only, no agent narration"
    return "ok", "reachable"


def build_txt(results: list[dict], cfg) -> str:
    W = 78
    L = ["=" * W, "  DATA ACCESS REPORT", "  narrative-layer-agents \u2014 nothing was downloaded",
         "=" * W, ""]

    L += ["-" * W, "SUMMARY", "-" * W]
    pad = max(len(r["key"]) for r in results)
    for r in results:
        v, why = verdict(r)
        size = _human(r.get("text_bytes", 0)) if r.get("text_bytes") else "unknown"
        L.append(f"  [{v:^5}] {r['key']:<{pad}}  text {size:>10}   {why}")
    L.append("")

    for r in results:
        v, why = verdict(r)
        L += ["-" * W, f"{r['key'].upper()}  ({r['role']})", "-" * W]
        L.append(f"  id             {r['id']}")
        L.append(f"  licence        {r['licence']}")
        L.append(f"  status         HTTP {r.get('http_status')}  |  gated: {r.get('gated')}")
        L.append(f"  rows readable  {r.get('rows_readable')}")
        if r.get("head_sha"):
            L.append(f"  head           {r['head_sha']}")
        if r.get("last_modified"):
            L.append(f"  last modified  {r['last_modified']}")
        if r.get("total_bytes"):
            L.append(f"  size           {_human(r['total_bytes'])} total")
            L.append(f"                 {_human(r.get('text_bytes', 0))} text / "
                     f"{_human(r.get('structured_bytes', 0))} structured / "
                     f"{_human(r.get('media_bytes', 0))} media ({r.get('n_files', 0):,} files)")
            if r.get("structured_bytes", 0) > 1e9:
                L.append("                 NB: parquet/arrow files often embed images inline,")
                L.append("                 so 'structured' is not text you can cheaply download.")
        if r.get("largest_text_files"):
            L.append("  largest text files")
            for f in r["largest_text_files"]:
                L.append(f"     {_human(f['bytes']):>10}  {f['file']}")
        if r.get("splits"):
            L.append(f"  splits         {', '.join(str(s) for s in r['splits'])}")
        for split, d in (r.get("splits_detail") or {}).items():
            L.append(f"     {split}: {d.get('submissions')} submissions, "
                     f"newest {d.get('newest_submission')}, "
                     f"trajs/ present: {d.get('has_trajs_dir')}")

        nar = r.get("narrative")
        if nar:
            L.append("")
            L.append("  NARRATIVE PROBE  (does this corpus contain agent prose?)")
            if nar.get("error"):
                L.append(f"     {nar['error']}")
            elif nar.get("has_agent_narration"):
                L.append(f"     YES \u2014 agent-authored prose found "
                         f"({nar['n_prose_fields']} prose field(s), longest "
                         f"{nar['longest_chars']} chars, probed {nar.get('probed_file')})")
                for f in nar["prose_fields"][:4]:
                    L.append(f"       [{f['role']:^11}] {f['field']} ({f['chars']} ch): {f['excerpt']}")
            elif nar.get("instruction_only"):
                L.append(f"     NO \u2014 prose exists, but it is the TASK GIVEN TO the agent,")
                L.append(f"     not narration authored BY it. Probed {nar.get('probed_file')}.")
                if nar.get("splits_examined"):
                    L.append(f"     Splits examined: {', '.join(nar['splits_examined'])}")
                if nar.get("available_fields"):
                    L.append(f"     Fields present: {', '.join(nar['available_fields'])}")
                for f in nar["prose_fields"][:4]:
                    L.append(f"       [{f['role']:^11}] {f['field']} ({f['chars']} ch): {f['excerpt']}")
                L.append("")
                L.append("     This corpus records the instruction and WHAT was done. It has no")
                L.append("     stated plan and no self-report, so it cannot support RQ1, RQ2 or")
                L.append("     RQ3. Use it as an action-log or task source only, or run an agent")
                L.append("     scaffold over these tasks yourself and analyse traces you control.")
            else:
                L.append(f"     NO \u2014 the sampled record has no field longer than "
                         f"{NARRATIVE_MIN_CHARS} characters.")
                L.append(f"     Probed: {nar.get('probed_file')}")
                L.append("     This corpus records WHAT was done, not what the agent SAID it")
                L.append("     would do or HAD done. It cannot support RQ1, RQ2, or RQ3 as")
                L.append("     specified. Treat it as an action-log source only, or replace")
                L.append("     the replication arm with traces you generate yourself.")
        L.append("")

    blockers = [r for r in results if verdict(r)[0] == "BLOCK"]
    warns = [r for r in results if verdict(r)[0] == "WARN"]
    L += ["-" * W, "WHAT TO DO", "-" * W]
    if blockers:
        for r in blockers:
            L.append(f"  {r['key']}: {verdict(r)[1]}")
            if r.get("gated"):
                L.append("    Set HF_TOKEN in .env, then open the dataset page on")
                L.append("    huggingface.co and accept the terms. The gate auto-approves,")
                L.append("    but not until you have clicked through.")
        L.append("")
    if warns:
        for r in warns:
            L.append(f"  {r['key']}: {verdict(r)[1]}")
        L.append("    A corpus without agent prose cannot answer RQ1 to RQ3. Either scope")
        L.append("    it to an action-log role, or generate your own traces by running an")
        L.append("    agent scaffold over the same tasks, which is a few hours of compute")
        L.append("    and gives you a scaffold you control.")
        L.append("")
    if not blockers and not warns:
        L.append("  Every enabled corpus is reachable and carries agent narration.")
        L.append("  Proceed to data_collection/01_fetch_primary_corpora.py.")
    L += ["", "=" * W]
    return "\n".join(L)


def main() -> int:
    cfg = load_config()
    run = start_run(__file__, cfg)
    token = _read_env("HF_TOKEN")
    enabled = cfg.enabled_corpora
    disabled = [c for c in cfg.corpora.values() if not c.enabled]

    run.config_block({
        "corpora enabled": len(enabled),
        "corpora disabled": ", ".join(c.key for c in disabled) or "none",
        "HF_TOKEN": "found" if token else "NOT FOUND",
        "downloads": "none (metadata probe only)",
    })

    results: list[dict] = []
    for i, corpus in enumerate(enabled):
        with run.step(f"probing {corpus.key}", total=len(enabled) if i == 0 else None) as st:
            if corpus.kind == "huggingface_dataset":
                res = probe_huggingface(corpus, token)
            elif corpus.kind == "git_repo":
                res = probe_git_repo(corpus, token)
            else:
                res = {"key": corpus.key, "kind": corpus.kind, "id": corpus.id,
                       "role": corpus.role, "licence": corpus.licence,
                       "reachable": False, "error": f"unknown kind '{corpus.kind}'"}
            results.append(res)
            v, why = verdict(res)
            st.detail(f"[{v}] {why}"[:44])

    for r in results:
        v, why = verdict(r)
        if v == "BLOCK":
            run.error(f"{r['key']}: {why}")
        elif v == "WARN":
            run.warn(f"{r['key']}: {why}")

    text_total = sum(r.get("text_bytes", 0) for r in results)
    media_total = sum(r.get("media_bytes", 0) for r in results)
    run.summary({
        "reachable": f"{sum(bool(r.get('reachable')) for r in results)} of {len(results)}",
        "carry agent prose": sum(1 for r in results
                                 if (r.get("narrative") or {}).get("has_prose_fields")),
        "text to download": _human(text_total),
        "media if unfiltered": _human(media_total),
        "blockers": sum(1 for r in results if verdict(r)[0] == "BLOCK"),
    })

    man = run_manifest(run, cfg, inputs=[CORPORA_FILE])
    rows = [{"corpus": r["key"], "role": r["role"], "licence": r["licence"],
             "reachable": r.get("reachable"), "gated": r.get("gated"),
             "rows_readable": r.get("rows_readable"),
             "text_bytes": r.get("text_bytes"), "media_bytes": r.get("media_bytes"),
             "has_agent_prose": (r.get("narrative") or {}).get("has_prose_fields"),
             "verdict": verdict(r)[0], "reason": verdict(r)[1]} for r in results]
    save_csv(rows, OUT.csv("data_access_summary.csv"), run)
    save_json({"corpora": results, "disabled": [c.key for c in disabled]},
              OUT.json("data_access_report.json"), run, manifest=man)
    save_txt(build_txt(results, cfg), OUT.txt("data_access_report.txt"), run)

    blockers = sum(1 for r in results if verdict(r)[0] == "BLOCK")
    run.done("all corpora reachable" if not blockers else f"{blockers} blocker(s)")
    return 1 if blockers else 0


if __name__ == "__main__":
    raise SystemExit(main())
