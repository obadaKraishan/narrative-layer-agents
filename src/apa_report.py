"""Builds the APA 7 statistical reports. Every result requires an effect size."""

from __future__ import annotations

# Allow `python src/<module>.py` to work as well as `from src.<module> import ...`
if __package__ in (None, ""):  # pragma: no cover - direct execution only
    import sys as _sys, pathlib as _pl
    _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

import datetime as _dt
import math
import pathlib
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "APAReport", "EffectSize", "Result", "Assumption",
    "fmt_p", "fmt_num", "fmt_ci", "fmt_stats", "text_table",
    "APAReportError",
]

WIDTH = 78
RULE = "=" * WIDTH
THIN = "-" * WIDTH


class APAReportError(ValueError):
    """Raised when a report would violate the reporting standard."""


# Statistics bounded by +/-1, which APA 7 reports without a leading zero.
_NO_LEADING_ZERO = {
    "p", "r", "r2", "R2", "R²", "alpha", "α", "kappa", "κ", "ICC", "icc",
    "eta2", "η²", "partial_eta2", "omega2", "ω²", "cliffs_delta", "delta", "δ",
    "auc", "f1", "precision", "recall", "accuracy", "marginal_r2",
    "conditional_r2", "partial_r2", "krippendorff_alpha",
}


def _strip_zero(s: str) -> str:
    """0.42 -> .42, -0.42 -> -.42. APA drops the leading zero on bounded stats."""
    if s.startswith("0."):
        return s[1:]
    if s.startswith("-0."):
        return "-" + s[2:]
    return s


def fmt_num(value: Any, decimals: int = 2, name: str | None = None) -> str:
    """Format a statistic APA-style, dropping the leading zero where the
    statistic cannot exceed 1 in magnitude."""
    if value is None:
        return "NA"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(v):
        return "NA"
    if math.isinf(v):
        return "\u221e" if v > 0 else "-\u221e"
    s = f"{v:.{decimals}f}"
    if name is not None and str(name).strip() in _NO_LEADING_ZERO:
        s = _strip_zero(s)
    return s


def fmt_p(p: Any, decimals: int = 3, bare: bool = False) -> str:
    """APA 7 p-value: no leading zero, three decimals, '< .001' at the floor.

    Returns the full 'p = .032' / 'p < .001' string so a p-value cannot be
    pasted into prose without its label. bare=True drops the leading 'p ' and
    the '=' for use inside a table column already headed 'p'.
    """
    label = "" if bare else "p "
    if p is None:
        return f"{label}{'' if bare else '= '}NA" if not bare else "NA"
    try:
        v = float(p)
    except (TypeError, ValueError):
        return str(p) if bare else f"p = {p}"
    if math.isnan(v):
        return "NA" if bare else "p = NA"
    if v < 0 or v > 1:
        raise APAReportError(f"p-value out of range: {v}")
    floor = 10 ** (-decimals)
    if v < floor:
        s = f"< {_strip_zero(f'{floor:.{decimals}f}')}"
    elif v > 1 - floor:
        s = f"> {_strip_zero(f'{1 - floor:.{decimals}f}')}"
    else:
        s = _strip_zero(f"{v:.{decimals}f}")
        return s if bare else f"p = {s}"
    return s if bare else f"p {s}"


def fmt_ci(low: Any, high: Any, level: float = 0.95, decimals: int = 2,
           name: str | None = None) -> str:
    """'95% CI [1.23, 1.88]'."""
    pct = int(round(level * 100))
    return f"{pct}% CI [{fmt_num(low, decimals, name)}, {fmt_num(high, decimals, name)}]"


def fmt_stats(stats: Mapping[str, Any], decimals: int = 2) -> str:
    """{'b': 0.42, 'SE': 0.11, 'z': 3.82} -> 'b = 0.42, SE = 0.11, z = 3.82'.

    Integer-valued entries (df, N) print without decimals; italicised symbols
    are left as plain text because the file is pasted into a manuscript where
    the styling is applied there.
    """
    parts = []
    for k, v in stats.items():
        if isinstance(v, (list, tuple)) and len(v) == 2:      # df pairs: F(2, 88)
            parts.append(f"{k}({int(v[0])}, {int(v[1])})")
            continue
        is_int_valued = isinstance(v, float) and float(v).is_integer()
        counts_key = str(k).lower() in {"df", "n", "df1", "df2", "k", "u", "w", "t_obs"}
        if isinstance(v, int) or (is_int_valued and (counts_key or abs(v) >= 10_000)):
            parts.append(f"{k} = {int(v):,}" if abs(v) >= 10_000 else f"{k} = {int(v)}")
        else:
            parts.append(f"{k} = {fmt_num(v, decimals, k)}")
    return ", ".join(parts)


# plain-text tables

def text_table(headers: Sequence[str], rows: Iterable[Sequence[Any]],
               aligns: Sequence[str] | None = None, indent: int = 2) -> list[str]:
    """Fixed-width table for the TXT report. Readable in a terminal, and
    pastes into a manuscript as a starting point for a real table."""
    rows = [[("" if c is None else str(c)) for c in r] for r in rows]
    headers = [str(h) for h in headers]
    ncol = len(headers)
    aligns = list(aligns or ["l"] + ["r"] * (ncol - 1))
    widths = [len(h) for h in headers]
    for r in rows:
        for i in range(ncol):
            if i < len(r):
                widths[i] = max(widths[i], len(r[i]))

    def line(cells: Sequence[str]) -> str:
        out = []
        for i in range(ncol):
            c = cells[i] if i < len(cells) else ""
            out.append(c.rjust(widths[i]) if aligns[i] == "r" else c.ljust(widths[i]))
        return " " * indent + "  ".join(out).rstrip()

    pad = " " * indent
    sep = pad + "  ".join("-" * w for w in widths)
    return [line(headers), sep, *[line(r) for r in rows]]


# report components

@dataclass(frozen=True)
class EffectSize:
    """An effect size and its confidence interval. Required on every result.

    This dataclass is why the report cannot contain a bare p-value: a Result
    will not construct without one.
    """
    name: str                          # 'OR', "Cohen's d", "Cliff's delta", 'R2'
    value: float
    ci: tuple[float, float] | None = None
    level: float = 0.95
    decimals: int = 2

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise APAReportError("EffectSize.name cannot be empty.")
        if self.value is None:
            raise APAReportError(f"EffectSize '{self.name}' has no value.")
        if self.ci is not None:
            lo, hi = self.ci
            if lo is not None and hi is not None and float(lo) > float(hi):
                raise APAReportError(
                    f"EffectSize '{self.name}' has a reversed CI: [{lo}, {hi}]."
                )

    def render(self) -> str:
        key = self.name.replace("'", "").replace(" ", "_").lower()
        base = f"{self.name} = {fmt_num(self.value, self.decimals, key)}"
        if self.ci is None:
            return base
        return f"{base}, {fmt_ci(self.ci[0], self.ci[1], self.level, self.decimals, key)}"


@dataclass
class Result:
    """One inferential test, rendered as a paste-ready APA sentence."""
    label: str
    stats: Mapping[str, Any]
    p: float | None
    effect: EffectSize
    test: str = ""
    n: int | None = None
    note: str = ""
    decimals: int = 2

    def __post_init__(self) -> None:
        if not isinstance(self.effect, EffectSize):
            raise APAReportError(
                f"Result '{self.label}' needs an EffectSize. Every test in this "
                "project reports an effect size with a confidence interval; "
                "a bare p-value is not acceptable at CHI."
            )
        if not self.label.strip():
            raise APAReportError("Result.label cannot be empty.")

    def is_significant(self, alpha: float = 0.05) -> bool | None:
        if self.p is None:
            return None
        try:
            return float(self.p) < alpha
        except (TypeError, ValueError):
            return None

    def sentence(self) -> str:
        parts = [self.label.rstrip(".,")]
        if self.stats:
            parts.append(fmt_stats(self.stats, self.decimals))
        if self.p is not None:
            parts.append(fmt_p(self.p))
        parts.append(self.effect.render())
        s = ", ".join(parts) + "."
        if self.note:
            s += f" {self.note.rstrip()}"
        return s


@dataclass
class Assumption:
    name: str
    finding: str
    passed: bool | None = None
    action: str = ""

    def render(self) -> str:
        mark = {True: "met", False: "VIOLATED", None: "checked"}[self.passed]
        s = f"{self.name}: {self.finding} [{mark}]"
        if self.action:
            s += f" Action taken: {self.action}"
        return s


@dataclass
class _Section:
    number: int
    title: str
    lines: list[str] = field(default_factory=list)
    filled: bool = False


# the report

_SECTION_TITLES = [
    "RUN HEADER",
    "SAMPLE DESCRIPTION",
    "DESCRIPTIVE STATISTICS",
    "ASSUMPTION CHECKS",
    "INFERENTIAL RESULTS (APA 7 PROSE, READY TO PASTE)",
    "EFFECT SIZES WITH CONFIDENCE INTERVALS",
    "MODEL COMPARISON",
    "ROBUSTNESS",
    "MULTIPLE-COMPARISON HANDLING",
    "METHOD PARAGRAPH (READY TO PASTE)",
    "TABLE AND FIGURE CAPTIONS",
]

_MISSING = "  [not applicable to this analysis \u2014 state why in the manuscript]"


class APAReport:
    """Accumulates the eleven sections and renders them to one fixed template."""

    def __init__(self, title: str, rq: str = "", manifest: Mapping[str, Any] | None = None,
                 cfg: Any = None, subtitle: str = ""):
        self.title = title
        self.subtitle = subtitle
        self.rq = rq
        self.manifest = dict(manifest or {})
        self.cfg = cfg
        self.alpha = float(getattr(getattr(cfg, "stats", None), "alpha", 0.05))
        self.ci_level = float(getattr(getattr(cfg, "stats", None), "ci_level", 0.95))
        self._sections = [_Section(i + 1, t) for i, t in enumerate(_SECTION_TITLES)]
        self._results: list[Result] = []
        self._assumptions: list[Assumption] = []
        self._warnings: list[str] = []
        self._build_run_header()

    # -- internals --------------------------------------------------------
    def _sec(self, n: int) -> _Section:
        return self._sections[n - 1]

    def _fill(self, n: int, lines: Iterable[str]) -> None:
        s = self._sec(n)
        s.lines.extend(lines)
        s.filled = True

    # -- 1. run header ----------------------------------------------------
    def _build_run_header(self) -> None:
        m = self.manifest
        rows = [
            ("script", m.get("script", "unknown")),
            ("git commit", str(m.get("git_commit", "unknown"))
             + ("  [UNCOMMITTED CHANGES]" if m.get("git_dirty") else "")),
            ("generated at", m.get("generated_at", _dt.datetime.now().isoformat(timespec="seconds"))),
            ("random seed", m.get("seed", "unset")),
            ("n runs per item", m.get("n_runs", "unset")),
            ("sample", m.get("sample") or "full corpus"),
            ("config sha256", str(m.get("config_sha256", "unknown"))[:16]),
            ("corpora sha256", str(m.get("corpora_sha256", "unknown"))[:16]),
            ("extractor snapshot", m.get("extractor_snapshot", "unset")),
            ("probe snapshot", m.get("probe_snapshot", "unset")),
            ("python", m.get("python", "unknown")),
        ]
        revs = m.get("corpus_revisions") or {}
        for k, v in revs.items():
            rows.append((f"corpus rev :: {k}", v))
        for f in m.get("inputs", []) or []:
            rows.append((f"input :: {f.get('path')}", f"sha256 {f.get('sha256')}  {f.get('size')}"))

        pad = max(len(k) for k, _ in rows)
        lines = [f"  {k:<{pad}}  {v}" for k, v in rows]
        if str(m.get("extractor_snapshot", "")).startswith("REPLACE_WITH"):
            lines.append("")
            lines.append("  WARNING: model snapshot IDs are placeholders. Results are not replicable")
            lines.append("           until config.yaml pins dated snapshot IDs.")
        self._fill(1, lines)

    # -- 2. sample --------------------------------------------------------
    def sample(self, exclusions: Sequence[tuple[str, int, str]] = (), **counts: Any) -> "APAReport":
        """Sample sizes plus the exclusion cascade as a flow.

        exclusions: (filter_name, n_dropped, reason), in the order applied.
        """
        lines: list[str] = []
        if counts:
            pad = max(len(k) for k in counts)
            for k, v in counts.items():
                label = k.replace("n_", "N ").replace("_", " ")
                lines.append(f"  {label:<{pad + 4}}  {v:,}" if isinstance(v, int)
                             else f"  {label:<{pad + 4}}  {v}")
        if exclusions:
            lines.append("")
            lines.append("  Exclusion cascade")
            start = counts.get("n_started") or counts.get("n_sessions_started")
            running = start
            rows = []
            if start is not None:
                rows.append(["started", f"{start:,}", "", ""])
            for name, dropped, reason in exclusions:
                running = None if running is None else running - int(dropped)
                rows.append([name, f"-{int(dropped):,}",
                             f"{running:,}" if running is not None else "", reason])
            if running is not None:
                rows.append(["analysed", "", f"{running:,}", ""])
            lines.extend(text_table(["filter", "dropped", "remaining", "reason"], rows,
                                    aligns=["l", "r", "r", "l"], indent=4))
            total = sum(int(d) for _, d, _ in exclusions)
            lines.append("")
            lines.append(f"  Total excluded: {total:,}"
                         + (f" ({total / start * 100:.1f}% of {start:,})" if start else ""))
        self._fill(2, lines)
        return self

    # -- 3. descriptives --------------------------------------------------
    def descriptives(self, rows: Sequence[Mapping[str, Any]], prose: str = "",
                     categorical: Sequence[Mapping[str, Any]] = ()) -> "APAReport":
        """Continuous measures as M, SD, Mdn, IQR, range, skew; categoricals as
        counts and percentages. Rendered as a table and, optionally, as prose."""
        lines: list[str] = []
        if rows:
            headers = ["variable", "n", "M", "SD", "Mdn", "IQR", "min", "max", "skew"]
            body = []
            for r in rows:
                body.append([
                    r.get("variable", ""),
                    f"{int(r['n']):,}" if r.get("n") is not None else "",
                    fmt_num(r.get("M"), 2), fmt_num(r.get("SD"), 2),
                    fmt_num(r.get("Mdn"), 2), fmt_num(r.get("IQR"), 2),
                    fmt_num(r.get("min"), 2), fmt_num(r.get("max"), 2),
                    fmt_num(r.get("skew"), 2),
                ])
            lines.append("  Continuous measures")
            lines.extend(text_table(headers, body, indent=4))
        if categorical:
            lines.append("")
            lines.append("  Categorical measures")
            body = [[c.get("variable", ""), c.get("level", ""),
                     f"{int(c.get('n', 0)):,}",
                     f"{float(c.get('pct', 0)):.1f}%"] for c in categorical]
            lines.extend(text_table(["variable", "level", "n", "%"], body,
                                    aligns=["l", "l", "r", "r"], indent=4))
        if prose:
            lines.append("")
            lines.extend(_wrap(prose, indent=2))
        self._fill(3, lines)
        return self

    # -- 4. assumptions ---------------------------------------------------
    def assumption(self, name: str, finding: str, passed: bool | None = None,
                   action: str = "") -> "APAReport":
        self._assumptions.append(Assumption(name, finding, passed, action))
        return self

    def assumptions(self, items: Iterable[Assumption | Mapping[str, Any]]) -> "APAReport":
        for it in items:
            if isinstance(it, Assumption):
                self._assumptions.append(it)
            else:
                self._assumptions.append(Assumption(**dict(it)))
        return self

    # -- 5 and 6. results and effect sizes --------------------------------
    def result(self, label: str, stats: Mapping[str, Any] | None = None,
               p: float | None = None, effect: EffectSize | None = None,
               test: str = "", n: int | None = None, note: str = "",
               decimals: int = 2) -> "APAReport":
        """Add one inferential result. `effect` is required."""
        if effect is None:
            raise APAReportError(
                f"Result '{label}' was added without an effect size.\n"
                "  Every test in this project reports an effect size with a CI. "
                "Pass effect=EffectSize(name, value, (low, high))."
            )
        r = Result(label=label, stats=dict(stats or {}), p=p, effect=effect,
                   test=test, n=n, note=note, decimals=decimals)
        self._check_significance_language(r)
        self._results.append(r)
        return self

    def _check_significance_language(self, r: Result) -> None:
        """Catch the classic slip: prose that says 'significantly' next to a
        p-value above alpha, or vice versa."""
        sig = r.is_significant(self.alpha)
        if sig is None:
            return
        text = r.label.lower()
        claims_sig = "significant" in text and not re.search(r"\b(not|no|non)[- ]?signif", text)
        claims_null = bool(re.search(r"\b(not|no|non)[- ]?signif", text))
        if claims_sig and not sig:
            self._warnings.append(
                f"'{r.label}' claims significance but {fmt_p(r.p)} at alpha = {self.alpha}."
            )
        if claims_null and sig:
            self._warnings.append(
                f"'{r.label}' claims a null result but {fmt_p(r.p)} at alpha = {self.alpha}."
            )

    def _render_results(self) -> list[str]:
        if not self._results:
            return []
        lines = []
        by_test: dict[str, list[Result]] = {}
        for r in self._results:
            by_test.setdefault(r.test or "", []).append(r)
        for test, group in by_test.items():
            if test:
                lines.append(f"  {test}")
                lines.append("")
            for r in group:
                lines.extend(_wrap(r.sentence(), indent=4 if test else 2))
                if r.n is not None:
                    lines.append(f"{'      ' if test else '    '}(N = {r.n:,})")
                lines.append("")
        return lines

    def _render_effects(self) -> list[str]:
        if not self._results:
            return []
        body = []
        for r in self._results:
            e = r.effect
            key = e.name.replace("'", "").replace(" ", "_").lower()
            body.append([
                _truncate(r.label, 42),
                e.name,
                fmt_num(e.value, e.decimals, key),
                fmt_num(e.ci[0], e.decimals, key) if e.ci else "",
                fmt_num(e.ci[1], e.decimals, key) if e.ci else "",
                fmt_p(r.p, bare=True) if r.p is not None else "",
            ])
        lines = text_table(
            ["result", "effect size", "value", "CI low", "CI high", "p"],
            body, aligns=["l", "l", "r", "r", "r", "r"], indent=2)
        lines.append("")
        lines.append(f"  Confidence intervals are {int(self.ci_level * 100)}%. "
                     f"Alpha = {self.alpha}.")
        missing_ci = [r.label for r in self._results if r.effect.ci is None]
        if missing_ci:
            lines.append("")
            lines.append("  WARNING: effect sizes without a confidence interval:")
            for lbl in missing_ci:
                lines.append(f"    - {lbl}")
        return lines

    # -- 7. model comparison ----------------------------------------------
    def model_comparison(self, models: Sequence[Mapping[str, Any]],
                         lrt: Sequence[Mapping[str, Any]] = (),
                         prose: str = "") -> "APAReport":
        lines: list[str] = []
        if models:
            body = [[m.get("model", ""),
                     fmt_num(m.get("AIC"), 1), fmt_num(m.get("BIC"), 1),
                     fmt_num(m.get("logLik"), 1),
                     m.get("df", ""),
                     fmt_num(m.get("marginal_R2"), 3, "marginal_r2"),
                     fmt_num(m.get("conditional_R2"), 3, "conditional_r2")]
                    for m in models]
            lines.extend(text_table(
                ["model", "AIC", "BIC", "logLik", "df", "marg R2", "cond R2"],
                body, aligns=["l", "r", "r", "r", "r", "r", "r"], indent=2))
        if lrt:
            lines.append("")
            lines.append("  Likelihood-ratio tests")
            body = [[t.get("comparison", ""), fmt_num(t.get("chi2"), 2),
                     t.get("df", ""), fmt_p(t.get("p"), bare=True)] for t in lrt]
            lines.extend(text_table(["comparison", "chi2", "df", "p"], body,
                                    aligns=["l", "r", "r", "r"], indent=4))
        if prose:
            lines.append("")
            lines.extend(_wrap(prose, indent=2))
        self._fill(7, lines)
        return self

    # -- 8. robustness ----------------------------------------------------
    def robustness(self, checks: Sequence[Mapping[str, Any]], prose: str = "") -> "APAReport":
        """Each check: {'check', 'result', 'conclusion_holds': bool, 'note'}.

        A conclusion that flips is stated plainly, in its own block, not
        softened into a footnote.
        """
        lines: list[str] = []
        if checks:
            body = [[c.get("check", ""), c.get("result", ""),
                     {True: "holds", False: "FLIPS", None: "n/a"}[c.get("conclusion_holds")],
                     c.get("note", "")] for c in checks]
            lines.extend(text_table(["check", "result", "conclusion", "note"], body,
                                    aligns=["l", "l", "l", "l"], indent=2))
            flipped = [c for c in checks if c.get("conclusion_holds") is False]
            if flipped:
                lines.append("")
                lines.append("  CONCLUSIONS THAT DID NOT HOLD")
                for c in flipped:
                    lines.extend(_wrap(f"- {c.get('check')}: {c.get('note') or c.get('result')}",
                                       indent=4))
        if prose:
            lines.append("")
            lines.extend(_wrap(prose, indent=2))
        self._fill(8, lines)
        return self

    # -- 9. multiple comparisons ------------------------------------------
    def multiple_comparisons(self, family: str, method: str = "holm",
                             rows: Sequence[Mapping[str, Any]] = (),
                             prose: str = "") -> "APAReport":
        lines = [f"  Family: {family}", f"  Correction: {method}", ""]
        if rows:
            body = [[r.get("test", ""),
                     fmt_p(r.get("p_uncorrected"), bare=True),
                     fmt_p(r.get("p_corrected"), bare=True),
                     "yes" if r.get("significant_after") else "no"] for r in rows]
            lines.extend(text_table(
                ["test", "p uncorrected", "p corrected", "sig. after correction"],
                body, aligns=["l", "r", "r", "r"], indent=2))
        if prose:
            lines.append("")
            lines.extend(_wrap(prose, indent=2))
        self._fill(9, lines)
        return self

    # -- 10. method paragraph ---------------------------------------------
    def method_paragraph(self, text: str) -> "APAReport":
        self._fill(10, _wrap(text, indent=2))
        return self

    # -- 11. captions ------------------------------------------------------
    def captions(self, tables: Sequence[Mapping[str, str]] = (),
                 figures: Sequence[Mapping[str, str]] = ()) -> "APAReport":
        """Each caption: {'number', 'caption', 'alt'}. Alt text is required by
        the CHI accessibility check, so it is drafted here rather than being
        invented at the last minute."""
        lines: list[str] = []
        for kind, items in (("Table", tables), ("Figure", figures)):
            for it in items:
                num = it.get("number", "?")
                lines.append(f"  {kind} {num}. {it.get('caption', '')}")
                alt = it.get("alt", "")
                if alt:
                    lines.extend(_wrap(f"Alt text: {alt}", indent=4))
                else:
                    lines.append("    Alt text: MISSING \u2014 required for CHI accessibility compliance.")
                lines.append("")
        self._fill(11, lines)
        return self

    # -- validation and rendering -----------------------------------------
    def validate(self) -> list[str]:
        """Every reason this report is not yet submission-grade."""
        problems: list[str] = []
        if not self._results:
            problems.append("No inferential results were added (section 5 is empty).")
        if not self._assumptions:
            problems.append("No assumption checks were recorded (section 4 is empty).")
        for r in self._results:
            if r.effect.ci is None:
                problems.append(f"Effect size for '{r.label}' has no confidence interval.")
        for n in (2, 3, 10):
            if not self._sec(n).filled:
                problems.append(f"Section {n} ({_SECTION_TITLES[n - 1]}) was never filled.")
        problems.extend(self._warnings)
        return problems

    def render(self, strict: bool = False) -> str:
        """Render the full report. strict=True refuses to render an incomplete
        one, which is what you want for the final regeneration of results."""
        # sections 4, 5, 6 are derived from accumulated state
        if self._assumptions:
            self._sec(4).lines = [f"  {a.render()}" for a in self._assumptions]
            self._sec(4).filled = True
        if self._results:
            self._sec(5).lines = self._render_results()
            self._sec(5).filled = True
            self._sec(6).lines = self._render_effects()
            self._sec(6).filled = True

        problems = self.validate()
        if strict and problems:
            raise APAReportError(
                "Report is not submission-grade:\n  - " + "\n  - ".join(problems))

        out: list[str] = [RULE]
        title = self.title if not self.rq else f"{self.rq.upper()} :: {self.title}"
        out.append(f"  {title}")
        if self.subtitle:
            out.append(f"  {self.subtitle}")
        out.append("  narrative-layer-agents \u2014 APA 7 statistical report")
        out.append(RULE)
        out.append("")
        out.append("  Paste-ready. Every test carries an effect size and a confidence")
        out.append("  interval; there are no bare p-values in this file.")
        out.append("")

        for s in self._sections:
            out.append(THIN)
            out.append(f"{s.number}. {s.title}")
            out.append(THIN)
            out.extend(s.lines if s.filled and s.lines else [_MISSING])
            out.append("")

        if problems:
            out.append(THIN)
            out.append("REPORT COMPLETENESS \u2014 resolve before the manuscript is final")
            out.append(THIN)
            for pr in problems:
                out.extend(_wrap(f"- {pr}", indent=2))
            out.append("")

        out.append(RULE)
        out.append(f"  end of report \u2014 {len(self._results)} inferential result(s), "
                   f"{len(self._assumptions)} assumption check(s)")
        out.append(RULE)
        return "\n".join(out) + "\n"

    def save(self, path: pathlib.Path | str, run: Any = None,
             strict: bool = False) -> pathlib.Path:
        from src.io_utils import save_txt
        return save_txt(self.render(strict=strict), path, run)


# helpers

def _wrap(text: str, indent: int = 0, width: int = WIDTH) -> list[str]:
    import textwrap
    pad = " " * indent
    out: list[str] = []
    for para in str(text).split("\n"):
        if not para.strip():
            out.append("")
            continue
        out.extend(textwrap.wrap(para.strip(), width=width - indent,
                                 initial_indent=pad, subsequent_indent=pad) or [pad])
    return out


def _truncate(s: str, n: int) -> str:
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "\u2026"


if __name__ == "__main__":   # `python src/apa_report.py` prints a worked example
    from src.config import load_config

    cfg = load_config()
    rep = APAReport(
        "Prospective divergence", rq="rq1", cfg=cfg,
        manifest={"script": "run_rq1.py", "git_commit": "a3f9c21", "seed": cfg.run.seed,
                  "n_runs": cfg.run.n_runs, "config_sha256": cfg.config_hash,
                  "corpora_sha256": cfg.corpora_hash,
                  "extractor_snapshot": cfg.llm.extractor_snapshot,
                  "python": "3.12.3", "corpus_revisions": {"swechat": "8b21f0c"}},
    )
    rep.sample(n_started=5851, n_sessions=5709, n_claims=41208, n_repositories=205,
               exclusions=[("no stated plan", 96, "no prospective span detected"),
                           ("fewer than 3 actions", 46, "below min_actions_per_session")])
    rep.descriptives(
        [{"variable": "divergence", "n": 5709, "M": 0.41, "SD": 0.22, "Mdn": 0.39,
          "IQR": 0.31, "min": 0.0, "max": 0.98, "skew": 0.34}],
        categorical=[{"variable": "outcome", "level": "success", "n": 3102, "pct": 54.3},
                     {"variable": "outcome", "level": "failure", "n": 2607, "pct": 45.7}])
    rep.assumption("Multicollinearity (VIF)", "all VIF < 2.4", passed=True)
    rep.assumption("Model convergence", "lbfgs converged in 148 iterations", passed=True)
    rep.result("Divergence significantly predicted task success",
               test="Mixed-effects logistic regression (random intercepts: repository, task)",
               stats={"b": 0.42, "SE": 0.11, "z": 3.82}, p=0.000133,
               effect=EffectSize("OR", 1.52, (1.23, 1.88)), n=5709)
    rep.result("Divergence was higher in successful than failed sessions",
               test="Mixed-effects logistic regression (random intercepts: repository, task)",
               stats={"U": 4128841.0}, p=0.0004,
               effect=EffectSize("Cliff's delta", 0.21, (0.09, 0.32)))
    rep.model_comparison(
        [{"model": "null", "AIC": 7821.4, "BIC": 7841.3, "logLik": -3907.7, "df": 3,
          "marginal_R2": 0.0, "conditional_R2": 0.11},
         {"model": "+ divergence", "AIC": 7808.1, "BIC": 7834.6, "logLik": -3900.1, "df": 4,
          "marginal_R2": 0.03, "conditional_R2": 0.14}],
        lrt=[{"comparison": "null vs + divergence", "chi2": 15.24, "df": 1, "p": 0.000095}])
    rep.robustness([
        {"check": "GUI-Odyssey replication", "result": "OR = 1.44 [1.10, 1.89]",
         "conclusion_holds": True, "note": ""},
        {"check": "alternative extractor model", "result": "OR = 1.19 [0.96, 1.47]",
         "conclusion_holds": False, "note": "direction preserved, CI crosses 1"}])
    rep.multiple_comparisons(
        "RQ1 moderator interactions (3 tests)", "holm",
        [{"test": "divergence x scaffold", "p_uncorrected": 0.021,
          "p_corrected": 0.063, "significant_after": False}])
    rep.method_paragraph(
        "Plan-execution divergence was computed for each session as one minus the "
        "normalised longest common subsequence between the agent's stated plan steps "
        "and its canonicalised action log. Task success was taken from the benchmark's "
        "own verifier. We fitted a mixed-effects logistic regression predicting success "
        "from divergence, with random intercepts for repository and task, and covariates "
        "for scaffold, model family, and session length.")
    rep.captions(
        figures=[{"number": "1", "caption": "Distribution of plan-execution divergence.",
                  "alt": "Histogram of divergence scores, right-skewed, mode near .35."}])
    print(rep.render())
