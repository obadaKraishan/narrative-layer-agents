"""CSV, JSON and text writers, with a provenance block on every JSON result."""

from __future__ import annotations

# Allow `python src/<module>.py` to work as well as `from src.<module> import ...`
if __package__ in (None, ""):  # pragma: no cover - direct execution only
    import sys as _sys, pathlib as _pl
    _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

import csv
import datetime as _dt
import hashlib
import json
import re
import os
import pathlib
import platform
import sys
from typing import Any, Iterable, Mapping, Sequence

from src.paths import REPO_ROOT, human_size, rel

__all__ = [
    "save_csv", "save_json", "save_txt", "save_figure",
    "_sanitize",
    "read_csv", "read_json", "run_manifest", "sha256_file", "atomic_write",
    "JSONEncoder",
]

_TMP_SUFFIX = ".tmp-write"


class JSONEncoder(json.JSONEncoder):
    """Serialises the types that actually show up in statistical results:
    numpy scalars and arrays, pandas NA, datetimes, sets, and Paths."""

    def default(self, o: Any) -> Any:
        # numpy / pandas without importing them at module load
        mod = type(o).__module__.split(".")[0]
        if mod in ("numpy", "pandas"):
            if hasattr(o, "item") and getattr(o, "size", 1) == 1:
                try:
                    return o.item()
                except Exception:
                    pass
            if hasattr(o, "tolist"):
                return o.tolist()
            if hasattr(o, "to_dict"):
                return o.to_dict()
            if o is not o:  # NaN
                return None
            return str(o)
        if isinstance(o, (_dt.datetime, _dt.date)):
            return o.isoformat()
        if isinstance(o, (set, frozenset)):
            return sorted(o, key=str)
        if isinstance(o, pathlib.Path):
            return rel(o)
        if isinstance(o, complex):
            return {"real": o.real, "imag": o.imag}
        if isinstance(o, float) and o != o:
            return None
        return str(o)


# atomic writing

_HOME = re.compile(r"(?:/Users|/home|/Volumes|/mnt/[a-z]/Users)/[^/\s'\"]+|[A-Za-z]:\\{1,2}Users\\{1,2}[^\\\s'\"]+"
                   r"|(?<=-)(?:Users|home)-[A-Za-z0-9._]+", re.I)


def redact_paths(text: Any) -> str:
    """Corpus text with home-directory and volume prefixes replaced, for anything written to outputs."""
    return _HOME.sub("~", str(text))


def atomic_write(path: pathlib.Path | str, text: str, encoding: str = "utf-8") -> pathlib.Path:
    """Write via a temporary sibling then rename. Never leaves a partial file."""
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + _TMP_SUFFIX)
    with tmp.open("w", encoding=encoding, newline="") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(p)
    return p


def sha256_file(path: pathlib.Path | str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with pathlib.Path(path).open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def _rows_from(data: Any) -> tuple[list[str], list[dict[str, Any]]]:
    """Accept a DataFrame, a list of dicts, or a dict of columns."""
    if hasattr(data, "to_dict") and hasattr(data, "columns"):        # DataFrame
        cols = [str(c) for c in data.columns]
        return cols, data.to_dict(orient="records")
    if isinstance(data, Mapping):                                     # dict of columns
        cols = list(data.keys())
        n = max((len(v) for v in data.values()), default=0)
        return cols, [{c: list(data[c])[i] if i < len(data[c]) else None for c in cols}
                      for i in range(n)]
    if isinstance(data, Sequence):                                    # list of dicts
        rows = list(data)
        cols: list[str] = []
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(str(k))
        return cols, [dict(r) for r in rows]
    raise TypeError(f"save_csv cannot handle {type(data).__name__}")


def save_csv(data: Any, path: pathlib.Path | str, run: Any = None,
             note: str = "", index: bool = False) -> pathlib.Path:
    """Tidy CSV only: one row per observation or per coefficient.

    No merged headers, no styling, no summary rows. If you find yourself
    wanting a total row, that belongs in the TXT report, not the CSV.
    """
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    if hasattr(data, "to_csv"):                                       # DataFrame fast path
        tmp = p.with_suffix(p.suffix + _TMP_SUFFIX)
        data.to_csv(tmp, index=index, encoding="utf-8")
        tmp.replace(p)
        n_rows = len(data)
    else:
        cols, rows = _rows_from(data)
        buf = []
        writer = csv.DictWriter(_ListWriter(buf), fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({c: r.get(c) for c in cols})
        atomic_write(p, "".join(buf))
        n_rows = len(rows)

    if run is not None:
        run.wrote(p, rows=n_rows, note=note)
    return p


class _ListWriter:
    """Minimal file-like sink so csv.DictWriter can build a string."""

    def __init__(self, sink: list[str]):
        self._sink = sink

    def write(self, s: str) -> int:
        self._sink.append(s)
        return len(s)


def read_csv(path: pathlib.Path | str) -> list[dict[str, Any]]:
    with pathlib.Path(path).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _sanitize(o: Any) -> Any:
    """Replace NaN and +/-Infinity with null, recursively.

    json.dumps emits bare NaN / Infinity tokens, which are not valid JSON and
    which every strict parser rejects. A results file that pandas can read but
    jq cannot is a reproducibility problem, so we normalise on the way out.
    """
    if isinstance(o, float):
        return None if (o != o or o in (float("inf"), float("-inf"))) else o
    if isinstance(o, Mapping):
        return {k: _sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_sanitize(v) for v in o]
    return o


def save_json(obj: Any, path: pathlib.Path | str, run: Any = None,
              manifest: Mapping[str, Any] | None = None, note: str = "") -> pathlib.Path:
    """The complete machine-readable result object.

    A manifest is attached under "_provenance". Passing one is strongly
    recommended: a results file without provenance cannot be defended in the
    R&R round, because nobody can tell which config produced it.
    """
    payload: Any = obj
    if manifest is not None:
        if isinstance(obj, Mapping):
            payload = {"_provenance": dict(manifest), **dict(obj)}
        else:
            payload = {"_provenance": dict(manifest), "result": obj}
    text = json.dumps(_sanitize(payload), indent=2, cls=JSONEncoder,
                      ensure_ascii=False, sort_keys=False, allow_nan=False)
    p = atomic_write(path, text + "\n")
    if run is not None:
        run.wrote(p, note=note)
    return p


def read_json(path: pathlib.Path | str) -> Any:
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def save_txt(text: str, path: pathlib.Path | str, run: Any = None,
             note: str = "") -> pathlib.Path:
    """The human-readable report. For APA reports, build the string with
    src.apa_report.APAReport and pass its .render() here."""
    if not text.endswith("\n"):
        text += "\n"
    p = atomic_write(path, text)
    if run is not None:
        run.wrote(p, note=note)
    return p


# figures

def save_figure(fig: Any, path: pathlib.Path | str, cfg: Any = None,
                run: Any = None, formats: Iterable[str] | None = None) -> list[pathlib.Path]:
    """Save one figure in every configured format. PNG at 300 dpi for review,
    PDF vector for camera ready. Returns every path written."""
    p = pathlib.Path(path)
    fmts = list(formats or getattr(getattr(cfg, "figures", None), "formats", ("png", "pdf")))
    dpi = getattr(getattr(cfg, "figures", None), "dpi", 300)
    written = []
    for fmt in fmts:
        out = p.with_suffix(f".{fmt}")
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight", format=fmt)
        written.append(out)
        if run is not None:
            run.wrote(out)
    return written


# provenance

def run_manifest(run: Any = None, cfg: Any = None,
                 inputs: Iterable[pathlib.Path | str] = (),
                 extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The provenance block that goes into every JSON result and every APA
    run header: what ran, at which commit, under which config, over which
    inputs, with which model snapshots.

    Input files are hashed so you can prove two runs read the same data.
    """
    man: dict[str, Any] = {
        "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "repo_root": str(REPO_ROOT.name),
    }
    if run is not None and hasattr(run, "manifest_fields"):
        man.update(run.manifest_fields())
    if cfg is not None and hasattr(cfg, "provenance"):
        man.update(cfg.provenance())

    ins = []
    for f in inputs:
        p = pathlib.Path(f)
        ins.append({
            "path": rel(p),
            "exists": p.exists(),
            "size": human_size(p) if p.exists() else None,
            "sha256": sha256_file(p)[:16] if p.exists() and p.is_file() else None,
        })
    if ins:
        man["inputs"] = ins
    if extra:
        man.update(dict(extra))
    return man


if __name__ == "__main__":   # `python src/io_utils.py` exercises every writer
    import tempfile
    from src.config import load_config
    from src.logging_utils import start_run

    cfg = load_config()
    with tempfile.TemporaryDirectory() as tmp:
        d = pathlib.Path(tmp)
        run = start_run(__file__, cfg, log_dir=d)
        run.config_block()
        rows = [{"session_id": f"s{i}", "divergence": round(0.1 * i, 3), "success": i % 2}
                for i in range(5)]
        with run.step("writing the three files", total=1) as st:
            save_csv(rows, d / "demo.csv", run)
            man = run_manifest(run, cfg, inputs=[cfg.config_path])
            save_json({"mean_divergence": 0.2, "n": 5}, d / "demo.json", run, manifest=man)
            save_txt("APA report body goes here.", d / "demo.txt", run)
            st.detail("csv + json + txt")
        run.summary({"rows written": len(rows)})
        run.done()
        print()
        print("--- demo.json ---")
        print((d / "demo.json").read_text()[:520])
