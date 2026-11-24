"""Console output and per-run log files."""

from __future__ import annotations

# Allow `python src/<module>.py` to work as well as `from src.<module> import ...`
if __package__ in (None, ""):  # pragma: no cover - direct execution only
    import sys as _sys, pathlib as _pl
    _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

import contextlib
import datetime as _dt
import pathlib
import subprocess
import sys
import time
from typing import Any, Iterator, Mapping

from src.paths import LOGS_DIR, REPO_ROOT, human_size, rel

__all__ = ["RunLogger", "start_run", "git_commit", "fmt_int", "fmt_value",
           "fmt_secs", "is_identifier_key", "RULE"]

RULE = "=" * 60
_WIDTH = 60


# small formatters

_ID_KEY_HINTS = ("seed", "id", "hash", "commit", "year", "revision", "rev", "port")


def is_identifier_key(key: Any) -> bool:
    k = str(key).lower()
    return any(h in k.split() or h in k.replace("_", " ").split() or k.endswith(h)
               for h in _ID_KEY_HINTS)


def fmt_int(n: Any) -> str:
    """1234567 -> '1,234,567'. Non-numbers pass through untouched."""
    try:
        return f"{int(n):,}"
    except (TypeError, ValueError):
        return str(n)


def fmt_value(key: Any, value: Any) -> str:
    """Format a value for a CONFIG or SUMMARY line, respecting identifiers."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int) and not is_identifier_key(key):
        return fmt_int(value)
    return str(value)


def fmt_secs(seconds: float) -> str:
    """3.2 -> '3.2s'; 363 -> '6m03s'; 7205 -> '2h00m'."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        return f"{int(seconds // 60)}m{int(seconds % 60):02d}s"
    return f"{int(seconds // 3600)}h{int((seconds % 3600) // 60):02d}m"


def git_commit(short: bool = True) -> str:
    """Current commit hash, or 'nogit' outside a repository."""
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short" if short else "HEAD", "HEAD"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        h = out.stdout.strip().splitlines()[0] if out.stdout.strip() else ""
        return h or "nogit"
    except Exception:
        return "nogit"


def git_is_dirty() -> bool:
    """True when tracked files have uncommitted changes. Recorded in the run header so a report can never claim
    provenance it does not have. Untracked files, such as the outputs folders themselves, do not count."""
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        return bool(out.stdout.strip())
    except Exception:
        return False


# the logger

class _Step:
    """One [n/total] progress line, with an optional in-place progress bar."""

    def __init__(self, parent: "RunLogger", label: str, index: int, total: int):
        self.parent, self.label = parent, label
        self.index, self.total = index, total
        self._detail = ""
        self._t0 = time.monotonic()
        self._bar_active = False

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self._t0

    def detail(self, text: str) -> None:
        """Set the right-hand detail shown when the step closes."""
        self._detail = text

    def progress(self, done: int, total: int, note: str = "") -> None:
        """In-place bar. Written to the terminal only, never to the log file,
        so logs stay diffable."""
        total = max(int(total), 1)
        frac = min(max(done / total, 0.0), 1.0)
        filled = int(round(frac * 10))
        bar = "#" * filled + "-" * (10 - filled)
        eta = ""
        if 0 < frac < 1:
            eta = f"  eta {fmt_secs(self.elapsed * (1 - frac) / frac)}"
        head = f"  [{self.index}/{self.total}] {self.label:<32}"
        line = f"{head}... {bar} {frac * 100:3.0f}%{eta}  {note}".rstrip()
        if sys.stdout.isatty():
            sys.stdout.write("\r" + line[:160].ljust(120))
            sys.stdout.flush()
            self._bar_active = True

    def _close(self) -> None:
        if self._bar_active and sys.stdout.isatty():
            sys.stdout.write("\r" + " " * 120 + "\r")
            sys.stdout.flush()
        head = f"  [{self.index}/{self.total}] {self.label:<32}"
        detail = self._detail or "done"
        self.parent._emit(f"{head}... {detail:<28} {fmt_secs(self.elapsed):>8}")


class RunLogger:
    """Owns the banner, the blocks, and the log file for one script run."""

    def __init__(self, script_file: str | pathlib.Path, cfg: Any = None,
                 log_dir: pathlib.Path | None = None, echo: bool = True):
        self.script_path = pathlib.Path(script_file).resolve()
        self.script_name = self.script_path.name
        self.cfg = cfg
        self.echo = echo
        self.started_at = _dt.datetime.now()
        self._t0 = time.monotonic()
        self._step_index = 0
        self._step_total = 0
        self._written: list[tuple[pathlib.Path, str]] = []
        self.commit = git_commit()
        self.dirty = git_is_dirty()
        self.seed = getattr(getattr(cfg, "run", None), "seed", None)

        log_dir = pathlib.Path(log_dir or LOGS_DIR)
        log_dir.mkdir(parents=True, exist_ok=True)
        stem = self.script_path.stem
        stamp = self.started_at.strftime("%Y-%m-%d_%H%M")
        self.log_path = log_dir / f"{stamp}_{stem}.log"
        self._fh = self.log_path.open("w", encoding="utf-8")

        self._banner()

    # -- plumbing ---------------------------------------------------------
    def _emit(self, line: str = "") -> None:
        if self.echo:
            print(line)
        self._fh.write(line + "\n")
        self._fh.flush()

    def _banner(self) -> None:
        seed = self.seed if self.seed is not None else "unset"
        dirty = "  [UNCOMMITTED CHANGES]" if self.dirty else ""
        self._emit(RULE)
        self._emit(f"  {self.script_name}")
        self._emit(f"  narrative-layer-agents | commit {self.commit} | seed {seed}{dirty}")
        self._emit(f"  started {self.started_at:%Y-%m-%d %H:%M:%S}")
        self._emit(RULE)
        self._emit()

    # -- blocks -----------------------------------------------------------
    def config_block(self, extra: Mapping[str, Any] | None = None) -> None:
        """Print CONFIG. Merges cfg.as_console_block() with anything extra."""
        items: dict[str, Any] = {}
        if self.cfg is not None and hasattr(self.cfg, "as_console_block"):
            items.update(self.cfg.as_console_block())
        if extra:
            items.update(extra)
        if not items:
            return
        self._emit("CONFIG")
        pad = max(len(str(k)) for k in items)
        for k, v in items.items():
            self._emit(f"  {str(k):<{pad}} : {fmt_value(k, v)}")
        self._emit()

    @contextlib.contextmanager
    def step(self, label: str, total: int | None = None) -> Iterator[_Step]:
        """Context manager for one numbered step. `total` may be given once on
        the first step and is remembered for the rest."""
        if total is not None:
            self._step_total = int(total)
        self._step_index += 1
        st = _Step(self, label, self._step_index, self._step_total or self._step_index)
        try:
            yield st
        finally:
            st._close()

    def note(self, text: str) -> None:
        """A single indented informational line."""
        self._emit(f"      {text}")

    def warn(self, text: str) -> None:
        self._emit(f"  WARNING: {text}")

    def error(self, text: str) -> None:
        self._emit(f"  ERROR:   {text}")

    def summary(self, items: Mapping[str, Any]) -> None:
        self._emit()
        self._emit("SUMMARY")
        pad = max((len(str(k)) for k in items), default=0)
        for k, v in items.items():
            self._emit(f"  {str(k):<{pad}}  {fmt_value(k, v)}")

    def wrote(self, path: pathlib.Path | str, rows: int | None = None,
              note: str = "") -> pathlib.Path:
        """Register an output file. Printed together in the WROTE block."""
        p = pathlib.Path(path)
        bits = []
        if rows is not None:
            bits.append(f"{fmt_int(rows)} rows")
        bits.append(human_size(p))
        if note:
            bits.append(note)
        self._written.append((p, "  ".join(bits)))
        return p

    def _wrote_block(self) -> None:
        if not self._written:
            return
        self._emit()
        self._emit("WROTE")
        pad = max(len(rel(p)) for p, _ in self._written)
        for p, meta in self._written:
            self._emit(f"  {rel(p):<{pad}}  {meta}")
        self._emit(f"  {rel(self.log_path)}")

    def done(self, message: str = "") -> None:
        self._wrote_block()
        self._emit()
        self._emit(f"DONE in {fmt_secs(time.monotonic() - self._t0)}" + (f" :: {message}" if message else ""))
        self._emit(RULE)
        self._fh.close()

    def fail(self, message: str, fix: str = "") -> None:
        """Print a failure the same way every time, then exit non-zero.
        Always suggests a fix rather than dumping a traceback."""
        self._emit()
        self._emit("FAILED")
        self._emit(f"  {message}")
        if fix:
            self._emit(f"  Fix: {fix}")
        self._emit(f"  log: {rel(self.log_path)}")
        self._emit(RULE)
        self._fh.close()
        raise SystemExit(1)

    # -- convenience ------------------------------------------------------
    @property
    def elapsed(self) -> float:
        return time.monotonic() - self._t0

    def manifest_fields(self) -> dict[str, Any]:
        """Provenance fields for io_utils.run_manifest and the APA header."""
        return {
            "script": self.script_name,
            "git_commit": self.commit,
            "git_dirty": self.dirty,
            "started_at": self.started_at.isoformat(timespec="seconds"),
            "log_file": rel(self.log_path),
            "seed": self.seed,
        }


def start_run(script_file: str | pathlib.Path, cfg: Any = None, **kw) -> RunLogger:
    """Open a run: prints the banner and opens the log file."""
    return RunLogger(script_file, cfg=cfg, **kw)


if __name__ == "__main__":   # `python src/logging_utils.py` prints a demo
    import tempfile
    from src.config import load_config

    cfg = load_config()
    with tempfile.TemporaryDirectory() as tmp:
        run = start_run(__file__, cfg, log_dir=pathlib.Path(tmp))
        run.config_block({"corpus": "swechat @ rev 8b21f0c", "sessions in": 5851})
        with run.step("loading canonical actions", total=3) as st:
            time.sleep(0.05); st.detail("5,851 sessions")
        with run.step("loading plan and claim units") as st:
            time.sleep(0.03); st.detail("41,208 units")
        with run.step("aligning claims to actions") as st:
            time.sleep(0.04); st.detail("5,709 aligned")
        run.summary({
            "mean omission rate": "0.31 (SD 0.19)",
            "mean commission rate": "0.08 (SD 0.11)",
            "sessions dropped": 142,
        })
        demo = pathlib.Path(tmp) / "demo.csv"
        demo.write_text("session_id,omission_rate\n" + "\n".join(f"s{i},0.31" for i in range(5709)))
        run.wrote(demo, rows=5709)
        run.done()
