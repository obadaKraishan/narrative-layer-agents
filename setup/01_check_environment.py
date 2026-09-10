#!/usr/bin/env python
"""Checks Python, dependencies, disk space, .env, directories and configuration."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.config import ConfigError, load_config          # noqa: E402
from src.io_utils import run_manifest, save_json, save_txt  # noqa: E402
from src.logging_utils import start_run                  # noqa: E402
from src.paths import (                                  # noqa: E402
    CONFIG_FILE, CORPORA_FILE, DATA_DIR, ENV_FILE, Outputs, REPO_ROOT,
    ensure_dirs, rel,
)

OUT = Outputs(__file__)

MIN_PYTHON = (3, 10)          # src/ uses PEP 604 unions (X | Y)
MIN_FREE_GB = 25.0            # enough for SWE-chat + SWE-bench, not the GUI images

# .env keys, and whether a missing value blocks the run.
ENV_KEYS = [
    ("HF_TOKEN", "blocking", "the gated primary corpus"),
    ("ANTHROPIC_API_KEY", "later", "plan and claim extraction"),
    ("OPENAI_API_KEY", "later", "alternative extraction provider"),
]

BLOCKER, WARNING, OK = "BLOCK", "WARN", "ok"


class Checks:
    """Collects results so the console, the JSON, and the TXT agree exactly."""

    def __init__(self):
        self.rows: list[dict] = []

    def add(self, name: str, status: str, detail: str, fix: str = "") -> None:
        self.rows.append({"check": name, "status": status, "detail": detail, "fix": fix})

    @property
    def blockers(self) -> list[dict]:
        return [r for r in self.rows if r["status"] == BLOCKER]

    @property
    def warnings(self) -> list[dict]:
        return [r for r in self.rows if r["status"] == WARNING]

    def counts(self) -> dict[str, int]:
        return {
            "ok": sum(r["status"] == OK for r in self.rows),
            "warnings": len(self.warnings),
            "blockers": len(self.blockers),
        }


# individual checks

def check_python(c: Checks) -> None:
    v = sys.version_info
    got = f"{v.major}.{v.minor}.{v.micro}"
    if (v.major, v.minor) >= MIN_PYTHON:
        c.add("python version", OK, f"{got} (need >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]})")
    else:
        c.add("python version", BLOCKER, f"{got}, need >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]}",
              "src/ uses PEP 604 union syntax. Install a newer Python and rebuild the venv.")


def _parse_requirements(path: pathlib.Path) -> list[tuple[str, str | None]]:
    """(package, pinned_version) for every non-comment line."""
    out = []
    for line in path.read_text().splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        if "==" in line:
            name, _, ver = line.partition("==")
            out.append((name.strip(), ver.strip()))
        else:
            out.append((line.strip(), None))
    return out


# requirements name -> import name, where they differ
IMPORT_NAMES = {
    "PyYAML": "yaml", "python-dotenv": "dotenv", "scikit-learn": "sklearn",
    "huggingface-hub": "huggingface_hub", "pyarrow": "pyarrow", "Pillow": "PIL",
}

# Needed only for the extraction stage; missing ones warn rather than block.
DEFERRED = {"anthropic", "openai", "datasets", "huggingface-hub",
            "krippendorff", "statsmodels", "matplotlib", "scikit-learn"}


def check_packages(c: Checks, run) -> None:
    req = REPO_ROOT / "requirements.txt"
    if not req.exists():
        c.add("requirements.txt", BLOCKER, "missing", "Restore it from the Phase 1 archive.")
        return
    import importlib
    import importlib.metadata as md

    missing, mismatched, present = [], [], 0
    for pkg, pinned in _parse_requirements(req):
        mod = IMPORT_NAMES.get(pkg, pkg.replace("-", "_"))
        try:
            importlib.import_module(mod)
            present += 1
        except Exception:
            missing.append(pkg)
            continue
        if pinned:
            try:
                got = md.version(pkg)
                if got != pinned:
                    mismatched.append(f"{pkg} {got} != pinned {pinned}")
            except Exception:
                pass

    c.add("packages importable", OK if not missing else WARNING,
          f"{present} of {present + len(missing)} import cleanly")

    hard = [p for p in missing if p not in DEFERRED]
    soft = [p for p in missing if p in DEFERRED]
    if hard:
        c.add("required packages", BLOCKER, "missing: " + ", ".join(hard),
              "pip install -r requirements.txt")
    if soft:
        c.add("deferred packages", WARNING, "missing: " + ", ".join(soft),
              "Needed for the extraction stage. pip install -r requirements.txt.")
    if mismatched:
        c.add("version pins", WARNING, "; ".join(mismatched[:4]),
              "Versions drift changes results. Reinstall from requirements.txt before the "
              "final regeneration of results.")


def check_disk(c: Checks) -> None:
    target = DATA_DIR if DATA_DIR.exists() else REPO_ROOT
    usage = shutil.disk_usage(target)
    free_gb = usage.free / 1e9
    detail = f"{free_gb:.1f} GB free on the volume holding {rel(target)}"
    if free_gb >= MIN_FREE_GB:
        c.add("disk headroom", OK, detail)
    else:
        c.add("disk headroom", BLOCKER, detail,
              f"Need at least {MIN_FREE_GB:.0f} GB for the text corpora. Free space, or set "
              "HF_HOME in .env to a volume with room.")


def check_env(c: Checks) -> None:
    if not ENV_FILE.exists():
        c.add(".env", BLOCKER, "not found",
              "cp .env.example .env, then fill in HF_TOKEN.")
        return
    try:
        from dotenv import dotenv_values
        values = dotenv_values(ENV_FILE)
    except Exception:                                    # dotenv not installed yet
        values = {}
        for line in ENV_FILE.read_text().splitlines():
            line = line.split("#")[0].strip()
            if "=" in line:
                k, _, v = line.partition("=")
                values[k.strip()] = v.strip()

    c.add(".env", OK, f"found, {len([v for v in values.values() if v])} value(s) set")

    for key, when, why in ENV_KEYS:
        val = (values.get(key) or "").strip()
        if val:
            # wrapping quotes and stray whitespace both break auth silently
            if val[0] in "\"'" or val[-1] in "\"'":
                c.add(f".env {key}", WARNING, "value is wrapped in quotes",
                      "python-dotenv treats the quotes as part of the value. Remove them.")
            elif val != val.strip():
                c.add(f".env {key}", WARNING, "value has surrounding whitespace",
                      "Trim it; it will be sent as part of the credential.")
            else:
                c.add(f".env {key}", OK, f"set ({len(val)} chars)")
        elif when == "blocking":
            c.add(f".env {key}", BLOCKER, f"empty, needed for {why}",
                  "huggingface.co -> Settings -> Access Tokens -> New token (read scope), "
                  "then accept the terms on the SWE-chat dataset page.")
        else:
            c.add(f".env {key}", WARNING, f"empty, needed for {why}")


def check_directories(c: Checks) -> None:
    made = ensure_dirs()
    if made:
        c.add("directory tree", OK, f"created {len(made)} missing director(y/ies)")
    else:
        c.add("directory tree", OK, "all project directories present")

    expected = ["config", "src", "prompts", "setup", "data_collection",
                "data_processing", "validation", "analysis", "tests"]
    missing = [d for d in expected if not (REPO_ROOT / d).is_dir()]
    if missing:
        c.add("scaffold", BLOCKER, "missing: " + ", ".join(missing),
              "Restore the missing directories from the repository.")


def check_config(c: Checks) -> None:
    try:
        cfg = load_config()
    except ConfigError as e:
        c.add("config files", BLOCKER, str(e).splitlines()[0],
              "See the message above; config.py reports the exact key.")
        return None
    c.add("config files", OK,
          f"config {cfg.config_hash[:12]} | corpora {cfg.corpora_hash[:12]}")

    if cfg.llm.has_placeholders:
        c.add("model snapshots", WARNING, "config.yaml still holds REPLACE_WITH_* values",
              "Pin dated snapshot IDs. An alias is not a snapshot, and any "
              "script that calls a model refuses to run until these are real.")
    else:
        c.add("model snapshots", OK, "pinned")

    unpinned = [c_.key for c_ in cfg.enabled_corpora if not c_.is_pinned]
    if unpinned:
        c.add("corpus revisions", WARNING, "not pinned: " + ", ".join(unpinned),
              "A branch name is a moving target. Replace with commit SHAs so the "
              "corpus you analyse is the corpus you can re-download later.")
    else:
        c.add("corpus revisions", OK, "all pinned to commit SHAs")
    return cfg


def check_git(c: Checks) -> None:
    if not (REPO_ROOT / ".git").exists():
        c.add("git", WARNING, "not a git repository",
              "git init -b main. Provenance in every report depends on a commit hash.")
        return
    c.add("git", OK, "repository present")

    gi = REPO_ROOT / ".gitignore"
    if not gi.exists():
        c.add(".gitignore", BLOCKER, "missing",
              "Without it, data/ and .env can be committed. Restore from the Phase 1 archive.")
        return
    text = gi.read_text()
    missing = [p for p in ("data/", "logs/", ".env") if p not in text]
    if missing:
        c.add(".gitignore", BLOCKER, "does not exclude: " + ", ".join(missing),
              "Add those lines before your first commit.")
    else:
        c.add(".gitignore", OK, "excludes data/, logs/, .env")

    try:
        staged = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
                                capture_output=True, text=True, timeout=10).stdout
        # .gitkeep is tracked on purpose and is not data.
        risky = [l for l in staged.splitlines()
                 if (l[3:].startswith("data/") or l[3:].strip() == ".env")
                 and not l.strip().endswith(".gitkeep")]
        if risky:
            c.add("staged files", BLOCKER, f"{len(risky)} data or secret file(s) tracked",
                  "git rm --cached <path> for each. Never commit data/ or .env.")
        else:
            c.add("staged files", OK, "no data or secrets tracked")
    except Exception:
        pass


# report

def build_txt(c: Checks, cfg) -> str:
    W = 78
    L: list[str] = ["=" * W, "  ENVIRONMENT REPORT", "  narrative-layer-agents", "=" * W, ""]
    counts = c.counts()
    L.append(f"  {counts['ok']} passed, {counts['warnings']} warning(s), "
             f"{counts['blockers']} blocker(s)")
    L.append("")
    L.append("-" * W)
    L.append("ALL CHECKS")
    L.append("-" * W)
    pad = max(len(r["check"]) for r in c.rows)
    for r in c.rows:
        L.append(f"  [{r['status']:^5}] {r['check']:<{pad}}  {r['detail']}")
    L.append("")

    if c.blockers:
        L += ["-" * W, "BLOCKERS \u2014 fix these before continuing", "-" * W]
        for r in c.blockers:
            L.append(f"  {r['check']}: {r['detail']}")
            if r["fix"]:
                L.append(f"    Fix: {r['fix']}")
            L.append("")
    if c.warnings:
        L += ["-" * W, "WARNINGS \u2014 not blocking today", "-" * W]
        for r in c.warnings:
            L.append(f"  {r['check']}: {r['detail']}")
            if r["fix"]:
                L.append(f"    Fix: {r['fix']}")
            L.append("")

    L += ["-" * W, "NEXT STEP", "-" * W]
    if c.blockers:
        L.append("  Resolve the blockers above, then re-run this script.")
    else:
        L.append("  python setup/02_verify_data_access.py")
        L.append("  Probes every corpus for reachability, gate state, download size, and")
        L.append("  whether it actually contains agent narration. Downloads nothing.")
    L += ["", "=" * W]
    return "\n".join(L)


def main() -> int:
    run = start_run(__file__)
    run.config_block({"repo root": rel(REPO_ROOT), "python": sys.version.split()[0]})

    c = Checks()
    cfg = None
    with run.step("python and packages", total=5) as st:
        check_python(c)
        check_packages(c, run)
        st.detail(f"{c.counts()['ok']} ok")
    with run.step("disk and directories") as st:
        check_disk(c)
        check_directories(c)
        st.detail("checked")
    with run.step("environment file") as st:
        check_env(c)
        st.detail(f"{rel(ENV_FILE)}")
    with run.step("configuration") as st:
        cfg = check_config(c)
        st.detail("validated" if cfg else "FAILED")
    with run.step("git hygiene") as st:
        check_git(c)
        st.detail("checked")

    for r in c.blockers:
        run.error(f"{r['check']}: {r['detail']}")
        if r["fix"]:
            run.note(f"Fix: {r['fix']}")
    for r in c.warnings:
        run.warn(f"{r['check']}: {r['detail']}")

    counts = c.counts()
    run.summary({
        "checks passed": counts["ok"],
        "warnings": counts["warnings"],
        "blockers": counts["blockers"],
        "verdict": "READY" if not c.blockers else "NOT READY",
    })

    man = run_manifest(run, cfg, inputs=[CONFIG_FILE, CORPORA_FILE] if cfg else [])
    save_json({"counts": counts, "checks": c.rows,
               "ready": not c.blockers}, OUT.json("environment_report.json"), run, manifest=man)
    save_txt(build_txt(c, cfg), OUT.txt("environment_report.txt"), run)

    run.done("READY" if not c.blockers else f"{len(c.blockers)} blocker(s)")
    return 1 if c.blockers else 0


if __name__ == "__main__":
    raise SystemExit(main())
