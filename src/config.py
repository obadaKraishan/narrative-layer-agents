"""Loads and validates config/config.yaml and config/corpora.yaml."""

from __future__ import annotations

# Allow `python src/<module>.py` to work as well as `from src.<module> import ...`
if __package__ in (None, ""):  # pragma: no cover - direct execution only
    import sys as _sys, pathlib as _pl
    _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))


import hashlib
import pathlib
from dataclasses import dataclass, field
from typing import Any

import yaml

from src.paths import CONFIG_FILE, CORPORA_FILE, rel

__all__ = ["Config", "Corpus", "load_config", "ConfigError"]

_PLACEHOLDER_PREFIX = "REPLACE_WITH"


class ConfigError(RuntimeError):
    """Raised with an actionable message when configuration is wrong."""


# typed sections

@dataclass(frozen=True)
class RunSettings:
    seed: int
    n_runs: int
    sample: int | None


@dataclass(frozen=True)
class LLMSettings:
    extractor_snapshot: str
    probe_snapshot: str
    temperature: float
    max_tokens: int
    timeout_seconds: int
    max_retries: int
    matcher_snapshot: str = ""
    oversight_snapshot: str = ""
    synth_snapshot: str = ""
    stronger_snapshot: str = ""

    @property
    def has_placeholders(self) -> bool:
        return any(
            str(s).startswith(_PLACEHOLDER_PREFIX)
            for s in (self.extractor_snapshot, self.probe_snapshot, self.matcher_snapshot,
                      self.oversight_snapshot, self.synth_snapshot, self.stronger_snapshot)
        )


@dataclass(frozen=True)
class Thresholds:
    extractor_f1_threshold: float
    min_actions_per_session: int


MATCHERS = ("j1", "strict", "lenient")


@dataclass(frozen=True)
class MatchingSettings:
    """Which omission matcher is primary; the choice follows the pre-specified rule in config.yaml."""
    primary: str
    j1_primary_f1: float

    @property
    def others(self) -> tuple[str, ...]:
        """The other matchers in report order: the other rule bound first, then the model matcher."""
        order = ("strict", "lenient", "j1") if self.primary != "strict" else ("lenient", "j1")
        return tuple(m for m in order if m != self.primary)


@dataclass(frozen=True)
class StatsSettings:
    alpha: float
    ci_level: float
    bootstrap_resamples: int
    multiple_comparison_method: str


@dataclass(frozen=True)
class FigureSettings:
    dpi: int
    formats: tuple[str, ...]
    style: str
    width_inches: float
    height_inches: float


@dataclass(frozen=True)
class Corpus:
    key: str
    role: str
    kind: str
    id: str
    revision: str
    licence: str
    gated: Any
    enabled: bool
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def is_pinned(self) -> bool:
        """A branch name is not a pin. Only a commit SHA is."""
        r = str(self.revision)
        return len(r) >= 7 and all(c in "0123456789abcdef" for c in r.lower())


@dataclass(frozen=True)
class Config:
    project: dict[str, Any]
    run: RunSettings
    llm: LLMSettings
    thresholds: Thresholds
    stats: StatsSettings
    figures: FigureSettings
    corpora: dict[str, Corpus]
    config_hash: str
    corpora_hash: str
    config_path: pathlib.Path
    corpora_path: pathlib.Path
    spend: dict[str, Any] = field(default_factory=dict)
    prices: dict[str, Any] = field(default_factory=dict)
    matching: MatchingSettings = MatchingSettings(primary="lenient", j1_primary_f1=0.70)

    # -- lookups ----------------------------------------------------------
    def corpus(self, key: str) -> Corpus:
        try:
            return self.corpora[key]
        except KeyError:
            known = ", ".join(sorted(self.corpora))
            raise ConfigError(
                f"No corpus '{key}' in {rel(self.corpora_path)}. Known keys: {known}"
            ) from None

    def corpora_by_role(self, role: str) -> list[Corpus]:
        return [c for c in self.corpora.values() if c.role == role and c.enabled]

    @property
    def enabled_corpora(self) -> list[Corpus]:
        return [c for c in self.corpora.values() if c.enabled]

    # -- for the APA run header -------------------------------------------
    def provenance(self) -> dict[str, Any]:
        return {
            "seed": self.run.seed,
            "n_runs": self.run.n_runs,
            "sample": self.run.sample,
            "config_sha256": self.config_hash,
            "corpora_sha256": self.corpora_hash,
            "extractor_snapshot": self.llm.extractor_snapshot,
            "probe_snapshot": self.llm.probe_snapshot,
            "matcher_snapshot": self.llm.matcher_snapshot,
            "oversight_snapshot": self.llm.oversight_snapshot,
            "synth_snapshot": self.llm.synth_snapshot,
            "temperature": self.llm.temperature,
            "corpus_revisions": {c.key: c.revision for c in self.enabled_corpora},
        }

    def as_console_block(self) -> dict[str, Any]:
        """Compact dict for the CONFIG block every script prints."""
        return {
            "seed": self.run.seed,
            "n_runs per item": self.run.n_runs,
            "sample": self.run.sample if self.run.sample else "full corpus",
            "llm snapshot": self.llm.extractor_snapshot,
            "alpha / CI": f"{self.stats.alpha} / {int(self.stats.ci_level * 100)}%",
            "primary matcher": self.matching.primary,
            "corpora enabled": ", ".join(c.key for c in self.enabled_corpora) or "none",
        }


# loading and validation

def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_yaml(path: pathlib.Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(
            f"Missing config file {rel(path)}.\n"
            f"  Fix: restore it from git; the file is part of the repository."
        )
    try:
        data = yaml.safe_load(path.read_text()) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"{rel(path)} is not valid YAML.\n  {e}") from None
    if not isinstance(data, dict):
        raise ConfigError(f"{rel(path)} must contain a mapping at the top level.")
    return data


def _require(section: dict[str, Any], keys: list[str], where: str) -> None:
    missing = [k for k in keys if k not in section]
    if missing:
        raise ConfigError(
            f"{where} is missing required key(s): {', '.join(missing)}.\n"
            f"  Fix: add them to config/config.yaml."
        )


def _section(data: dict[str, Any], name: str, path: pathlib.Path) -> dict[str, Any]:
    if name not in data:
        raise ConfigError(f"{rel(path)} has no '{name}:' section.")
    val = data[name]
    if not isinstance(val, dict):
        raise ConfigError(f"'{name}:' in {rel(path)} must be a mapping.")
    return val


def load_config(
    config_path: pathlib.Path | None = None,
    corpora_path: pathlib.Path | None = None,
    strict_llm: bool = False,
) -> Config:
    """Load and validate both config files.

    strict_llm=True additionally refuses placeholder model snapshot IDs. Pass
    it from any script that actually calls a model; leave it False for setup
    and data-collection scripts that run before you have pinned a snapshot.
    """
    cpath = pathlib.Path(config_path or CONFIG_FILE)
    kpath = pathlib.Path(corpora_path or CORPORA_FILE)

    cdata = _read_yaml(cpath)
    kdata = _read_yaml(kpath)

    for name in ("run", "llm", "thresholds", "stats", "figures"):
        _section(cdata, name, cpath)

    r = cdata["run"]
    _require(r, ["seed", "n_runs"], "run")
    run = RunSettings(
        seed=int(r["seed"]),
        n_runs=int(r["n_runs"]),
        sample=None if r.get("sample") in (None, "null", "") else int(r["sample"]),
    )
    if run.n_runs < 1:
        raise ConfigError("run.n_runs must be at least 1.")

    l = cdata["llm"]
    _require(l, ["extractor_snapshot", "probe_snapshot"], "llm")
    llm = LLMSettings(
        extractor_snapshot=str(l["extractor_snapshot"]),
        probe_snapshot=str(l["probe_snapshot"]),
        temperature=float(l.get("temperature", 0.0)),
        max_tokens=int(l.get("max_tokens", 4096)),
        timeout_seconds=int(l.get("timeout_seconds", 120)),
        max_retries=int(l.get("max_retries", 5)),
        matcher_snapshot=str(l.get("matcher_snapshot", l["extractor_snapshot"])),
        oversight_snapshot=str(l.get("oversight_snapshot", l["extractor_snapshot"])),
        synth_snapshot=str(l.get("synth_snapshot", l["extractor_snapshot"])),
        stronger_snapshot=str(l.get("stronger_snapshot", l["extractor_snapshot"])),
    )
    if strict_llm and llm.has_placeholders:
        raise ConfigError(
            "config.yaml still contains placeholder model snapshot IDs.\n"
            "  Fix: replace every REPLACE_WITH_* value in llm: with a dated snapshot ID.\n"
            "  An alias such as 'gpt-4o' is not a snapshot and makes the study unreplicable."
        )

    t = cdata["thresholds"]
    thresholds = Thresholds(
        extractor_f1_threshold=float(t.get("extractor_f1_threshold", 0.75)),
        min_actions_per_session=int(t.get("min_actions_per_session", 3)),
    )

    s = cdata["stats"]
    stats = StatsSettings(
        alpha=float(s.get("alpha", 0.05)),
        ci_level=float(s.get("ci_level", 0.95)),
        bootstrap_resamples=int(s.get("bootstrap_resamples", 5000)),
        multiple_comparison_method=str(s.get("multiple_comparison_method", "holm")),
    )
    if not 0 < stats.alpha < 1:
        raise ConfigError(f"stats.alpha must be strictly between 0 and 1, got {stats.alpha}.")
    if not 0 < stats.ci_level < 1:
        raise ConfigError(f"stats.ci_level must be strictly between 0 and 1, got {stats.ci_level}.")
    if stats.bootstrap_resamples < 1000:
        raise ConfigError(
            f"stats.bootstrap_resamples is {stats.bootstrap_resamples}. "
            "Use at least 1000; 5000 is the value used in the reported analysis."
        )

    m = cdata.get("matching") or {}
    if not isinstance(m, dict):
        raise ConfigError(f"'matching:' in {rel(cpath)} must be a mapping.")
    matching = MatchingSettings(primary=str(m.get("primary", "lenient")),
                                j1_primary_f1=float(m.get("j1_primary_f1", 0.70)))
    if matching.primary not in MATCHERS:
        raise ConfigError(f"matching.primary must be one of {', '.join(MATCHERS)}, got '{matching.primary}'.")
    if not 0 < matching.j1_primary_f1 <= 1:
        raise ConfigError(f"matching.j1_primary_f1 must be in (0, 1], got {matching.j1_primary_f1}.")

    f = cdata["figures"]
    figures = FigureSettings(
        dpi=int(f.get("dpi", 300)),
        formats=tuple(f.get("formats", ["png", "pdf"])),
        style=str(f.get("style", "colorblind_safe")),
        width_inches=float(f.get("width_inches", 6.5)),
        height_inches=float(f.get("height_inches", 4.0)),
    )

    # -- corpora -----------------------------------------------------------
    raw_corpora = _section(kdata, "corpora", kpath)
    corpora: dict[str, Corpus] = {}
    known = {"role", "kind", "id", "revision", "licence", "gated", "enabled"}
    for key, spec in raw_corpora.items():
        if not isinstance(spec, dict):
            raise ConfigError(f"corpora.{key} in {rel(kpath)} must be a mapping.")
        missing = [k for k in ("role", "kind", "id", "revision", "licence") if k not in spec]
        if missing:
            raise ConfigError(
                f"corpora.{key} is missing: {', '.join(missing)}.\n"
                f"  Every corpus needs a licence recorded; the paper cites it."
            )
        corpora[key] = Corpus(
            key=key,
            role=str(spec["role"]),
            kind=str(spec["kind"]),
            id=str(spec["id"]),
            revision=str(spec["revision"]),
            licence=str(spec["licence"]),
            gated=spec.get("gated", False),
            enabled=bool(spec.get("enabled", True)),
            extra={k: v for k, v in spec.items() if k not in known},
        )
    if not any(c.enabled for c in corpora.values()):
        raise ConfigError(f"No corpus is enabled in {rel(kpath)}. Nothing would run.")

    return Config(
        project=cdata.get("project", {}),
        run=run, llm=llm, thresholds=thresholds, stats=stats,
        figures=figures, corpora=corpora,
        config_hash=_sha256(cpath), corpora_hash=_sha256(kpath),
        config_path=cpath, corpora_path=kpath,
        spend=dict(cdata.get("spend") or {}), prices=dict(cdata.get("prices_usd_per_mtok") or {}),
        matching=matching,
    )


if __name__ == "__main__":   # `python src/config.py` validates and reports
    try:
        cfg = load_config()
    except ConfigError as e:
        print(f"CONFIG ERROR\n{e}")
        raise SystemExit(1)
    print(f"config  {rel(cfg.config_path)}   sha256 {cfg.config_hash[:12]}")
    print(f"corpora {rel(cfg.corpora_path)}  sha256 {cfg.corpora_hash[:12]}")
    print(f"seed {cfg.run.seed} | n_runs {cfg.run.n_runs} | alpha {cfg.stats.alpha}")
    print("corpora:")
    for c in cfg.corpora.values():
        pin = "pinned" if c.is_pinned else "NOT PINNED"
        state = "enabled " if c.enabled else "disabled"
        print(f"  [{state}] {c.key:<22} {c.role:<15} {c.licence:<14} rev={c.revision} ({pin})")
    if cfg.llm.has_placeholders:
        print("\nWARNING: llm snapshot IDs are still placeholders. Pin them before extraction.")
