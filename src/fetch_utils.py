"""Selective corpus downloads and provenance records."""

from __future__ import annotations

if __package__ in (None, ""):  # pragma: no cover - direct execution only
    import sys as _sys, pathlib as _pl
    _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

import json
import os
import pathlib
import subprocess
import urllib.error
import urllib.request
from typing import Any, Iterable

from src.paths import ENV_FILE, rel

__all__ = [
    "read_env", "hf_api", "plan_download", "download_hf", "clone_repo",
    "file_records", "count_parquet_rows", "count_jsonl_lines",
    "DownloadPlan", "human_bytes",
]


def human_bytes(n: float) -> str:
    """'2.2 GB' from a byte count. paths.human_size takes a path; download
    plans deal in counts, because the files do not exist yet."""
    n = float(n or 0)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"

UA = "narrative-layer-agents/1.0 (academic research)"

# Never download these, whatever a corpus ships. The narrative layer is text.
IMAGE_PATTERNS = [
    "*.png", "*.jpg", "*.jpeg", "*.webp", "*.gif", "*.bmp", "*.svg",
    "*.mp4", "*.avi", "*.mov", "*.mkv", "*.wav", "*.mp3",
    "*.zip", "*.tar", "*.tar.gz", "*.7z", "*.rar",
    "*.z[0-9][0-9]", "screenshots/*", "*_images/*", "images/*",
]


def read_env(key: str) -> str | None:
    if not ENV_FILE.exists():
        return os.environ.get(key)
    for line in ENV_FILE.read_text().splitlines():
        line = line.split("#")[0].strip()
        if line.startswith(f"{key}="):
            return line.partition("=")[2].strip().strip("\"'") or None
    return os.environ.get(key)


def hf_api(token: str | None = None):
    from huggingface_hub import HfApi
    return HfApi(token=token, user_agent=UA)


class DownloadPlan:
    """What we are about to fetch, and what we are deliberately skipping.

    Printed before any bytes move, so the size is a decision rather than a
    surprise.
    """

    def __init__(self, repo_id: str, revision: str, files: list[dict],
                 skipped: list[dict], allow_patterns: list[str]):
        self.repo_id = repo_id
        self.revision = revision
        self.files = files
        self.skipped = skipped
        self.allow_patterns = allow_patterns

    @property
    def n_files(self) -> int:
        return len(self.files)

    @property
    def bytes(self) -> int:
        return sum(f.get("size") or 0 for f in self.files)

    @property
    def skipped_bytes(self) -> int:
        return sum(f.get("size") or 0 for f in self.skipped)

    def as_dict(self) -> dict[str, Any]:
        return {
            "repo_id": self.repo_id, "revision": self.revision,
            "allow_patterns": self.allow_patterns,
            "n_files": self.n_files, "bytes": self.bytes,
            "skipped_files": len(self.skipped), "skipped_bytes": self.skipped_bytes,
            "files": [{"file": f["file"], "size": f.get("size")} for f in self.files[:50]],
        }

    def print_to(self, run) -> None:
        run.note(f"plan: {self.n_files:,} file(s), {human_bytes(self.bytes)} to download")
        if self.skipped:
            run.note(f"      skipping {len(self.skipped):,} file(s), "
                     f"{human_bytes(self.skipped_bytes)} (images and archives)")
        for f in sorted(self.files, key=lambda x: -(x.get("size") or 0))[:6]:
            run.note(f"      {human_bytes(f.get('size') or 0):>10}  {f['file']}")


def _match(name: str, patterns: Iterable[str]) -> bool:
    import fnmatch
    return any(fnmatch.fnmatch(name, p) for p in patterns)


def plan_download(repo_id: str, revision: str, allow_patterns: list[str],
                  token: str | None = None, repo_type: str = "dataset") -> DownloadPlan:
    """Enumerate what would be downloaded. Moves no data."""
    api = hf_api(token)
    info = api.repo_info(repo_id, repo_type=repo_type, revision=revision,
                         files_metadata=True)
    keep, skip = [], []
    for s in info.siblings or []:
        rec = {"file": s.rfilename, "size": s.size, "sha": s.lfs.get("sha256") if s.lfs else None}
        if _match(s.rfilename, allow_patterns) and not _match(s.rfilename, IMAGE_PATTERNS):
            keep.append(rec)
        else:
            skip.append(rec)
    return DownloadPlan(repo_id, info.sha or revision, keep, skip, allow_patterns)


def download_hf(repo_id: str, revision: str, allow_patterns: list[str],
                local_dir: pathlib.Path, token: str | None = None,
                repo_type: str = "dataset") -> pathlib.Path:
    from huggingface_hub import snapshot_download
    local_dir.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=repo_id, repo_type=repo_type, revision=revision,
        local_dir=str(local_dir), allow_patterns=allow_patterns,
        ignore_patterns=IMAGE_PATTERNS, token=token, user_agent=UA,
    )
    return pathlib.Path(path)


def clone_repo(url: str, dest: pathlib.Path, depth: int = 1) -> dict[str, Any]:
    """Shallow clone, or fetch if it already exists. Returns the resolved SHA."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if (dest / ".git").exists():
        subprocess.run(["git", "-C", str(dest), "fetch", "--depth", str(depth)],
                       capture_output=True, timeout=900, check=False)
    else:
        r = subprocess.run(["git", "clone", "--depth", str(depth), url, str(dest)],
                           capture_output=True, text=True, timeout=1800)
        if r.returncode != 0:
            return {"ok": False, "error": r.stderr.strip()[:300]}
    sha = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"],
                         capture_output=True, text=True, timeout=30).stdout.strip()
    return {"ok": True, "path": str(dest), "sha": sha}


def file_records(root: pathlib.Path, pattern: str = "**/*") -> list[dict[str, Any]]:
    """Provenance record for every file actually on disk after a fetch."""
    out = []
    for p in sorted(root.glob(pattern)):
        if p.is_file() and ".git" not in p.parts and ".cache" not in p.parts:
            out.append({"file": rel(p), "bytes": p.stat().st_size})
    return out


def count_parquet_rows(path: pathlib.Path) -> int | None:
    """Row count without loading the file. Parquet keeps it in the footer."""
    try:
        import pyarrow.parquet as pq
        return pq.ParquetFile(path).metadata.num_rows
    except Exception:
        return None


def count_jsonl_lines(path: pathlib.Path, cap: int = 5_000_000) -> int | None:
    try:
        n = 0
        with path.open("rb") as fh:
            for _ in fh:
                n += 1
                if n > cap:
                    return None
        return n
    except Exception:
        return None
