"""Project paths. Every path in the codebase resolves through this module."""

from __future__ import annotations

import os
import pathlib
from typing import Iterable

__all__ = [
    "REPO_ROOT", "CONFIG_DIR", "SRC_DIR", "PROMPTS_DIR",
    "DATA_DIR", "DATA_RAW", "DATA_INTERIM", "DATA_PROCESSED", "DATA_CACHE",
    "LOGS_DIR", "TESTS_DIR",
    "CONFIG_FILE", "CORPORA_FILE", "ENV_FILE",
    "Outputs", "find_repo_root", "ensure_dirs", "rel", "human_size",
]

# repository root

_ROOT_MARKERS = ("config/config.yaml", "src/paths.py", "requirements.txt")


def find_repo_root(start: pathlib.Path | str | None = None) -> pathlib.Path:
    """Walk upward from `start` until every root marker is present.

    Falls back to the parent of src/ so the module still imports inside a
    partially built checkout.
    """
    here = pathlib.Path(start or __file__).resolve()
    if here.is_file():
        here = here.parent
    for candidate in (here, *here.parents):
        if all((candidate / m).exists() for m in _ROOT_MARKERS):
            return candidate
    return pathlib.Path(__file__).resolve().parents[1]


REPO_ROOT: pathlib.Path = find_repo_root()

# fixed locations
CONFIG_DIR = REPO_ROOT / "config"
SRC_DIR = REPO_ROOT / "src"
PROMPTS_DIR = REPO_ROOT / "prompts"
TESTS_DIR = REPO_ROOT / "tests"

_DATA_OVERRIDE = os.environ.get("NLA_DATA_DIR")
_OUTPUT_OVERRIDE = os.environ.get("NLA_OUTPUT_ROOT")

DATA_DIR = pathlib.Path(_DATA_OVERRIDE).resolve() if _DATA_OVERRIDE else REPO_ROOT / "data"   # gitignored
DATA_RAW = DATA_DIR / "raw"
DATA_INTERIM = DATA_DIR / "interim"
DATA_PROCESSED = DATA_DIR / "processed"
DATA_CACHE = DATA_DIR / "cache"

LOGS_DIR = REPO_ROOT / "logs"                 # gitignored
CONFIG_FILE = CONFIG_DIR / "config.yaml"
CORPORA_FILE = CONFIG_DIR / "corpora.yaml"
ENV_FILE = REPO_ROOT / ".env"

SESSIONS_CSV = DATA_PROCESSED / "sessions.csv"
CLAIMS_CSV = DATA_PROCESSED / "claims.csv"

_ALL_DIRS: tuple[pathlib.Path, ...] = (
    DATA_RAW, DATA_INTERIM, DATA_PROCESSED, DATA_CACHE, LOGS_DIR,
)


def ensure_dirs(extra: Iterable[pathlib.Path] = ()) -> list[pathlib.Path]:
    """Create every project directory that should exist. Idempotent."""
    made = []
    for d in (*_ALL_DIRS, *extra):
        if not d.exists():
            d.mkdir(parents=True, exist_ok=True)
            made.append(d)
    return made


def rel(path: pathlib.Path | str) -> str:
    """Path relative to the repo root, for printing. Never absolute in logs."""
    p = pathlib.Path(path).resolve()
    try:
        return str(p.relative_to(REPO_ROOT))
    except ValueError:
        pass
    try:
        return str(pathlib.Path("data") / p.relative_to(DATA_DIR))
    except ValueError:
        return p.name


def human_size(path: pathlib.Path | str) -> str:
    """'8.1 KB' style size for the WROTE block."""
    p = pathlib.Path(path)
    if not p.exists():
        return "missing"
    n = float(p.stat().st_size)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


# per-script output tree

class Outputs:
    """The outputs/ tree that sits beside a script.

        OUT = Outputs(__file__)
        OUT.csv("alignment_summary.csv")   -> .../outputs/csv/alignment_summary.csv
        OUT.json("alignment_stats.json")
        OUT.txt("alignment_report.txt")
        OUT.figure("flip_rate.png")

    Subdirectories are created on demand, so a script that writes no figures
    never creates an empty figures/ directory.
    """

    def __init__(self, script_file: str | pathlib.Path, base: pathlib.Path | None = None):
        self.script_path = pathlib.Path(script_file).resolve()
        self.script_name = self.script_path.name
        parent = base or self.script_path.parent
        if _OUTPUT_OVERRIDE and base is None:
            try:
                parent = pathlib.Path(_OUTPUT_OVERRIDE) / self.script_path.parent.relative_to(REPO_ROOT)
            except ValueError:
                pass
        self.root = parent / "outputs"

    def _sub(self, kind: str, name: str) -> pathlib.Path:
        d = self.root / kind
        d.mkdir(parents=True, exist_ok=True)
        return d / name

    def csv(self, name: str) -> pathlib.Path:
        return self._sub("csv", name)

    def json(self, name: str) -> pathlib.Path:
        return self._sub("json", name)

    def txt(self, name: str) -> pathlib.Path:
        return self._sub("txt", name)

    def figure(self, name: str) -> pathlib.Path:
        return self._sub("figures", name)

    def __repr__(self) -> str:
        return f"Outputs({rel(self.root)})"


if __name__ == "__main__":   # `python src/paths.py` prints the resolved layout
    print(f"REPO_ROOT      {REPO_ROOT}")
    for label, d in [
        ("config", CONFIG_DIR), ("src", SRC_DIR), ("prompts", PROMPTS_DIR),
        ("data/raw", DATA_RAW), ("data/interim", DATA_INTERIM),
        ("data/processed", DATA_PROCESSED), ("data/cache", DATA_CACHE),
        ("logs", LOGS_DIR),
    ]:
        mark = "ok " if d.exists() else "MISSING"
        print(f"  [{mark}] {label:<16} {rel(d)}")
