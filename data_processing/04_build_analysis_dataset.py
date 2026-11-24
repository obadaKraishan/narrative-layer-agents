#!/usr/bin/env python
"""Builds the session-level and claim-level analysis tables."""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import load_config                              # noqa: E402
from src.io_utils import run_manifest, save_csv, save_json, save_txt  # noqa: E402
from src.logging_utils import fmt_int, start_run                # noqa: E402
from src.paths import (                                         # noqa: E402
    DATA_INTERIM, DATA_PROCESSED, DATA_RAW, Outputs, rel,
)

OUT = Outputs(__file__)

SESSION_COLS = ["session_id", "repo_id", "user_id", "agent", "strategy",
                "turn_count", "tool_call_count", "duration_seconds",
                "prompt_count", "files_touched_count", "user_persona",
                "session_success", "agent_percentage", "agent_lines",
                "human_added", "human_modified", "human_removed",
                "total_committed", "created_at"]

DICTIONARY = {
    "session_id": "Session identifier (PK).",
    "divergence": "RQ1 primary DV. 1 - normalised LCS of plan and action type sequences.",
    "order_preservation": "RQ1. Normalised LCS; the complement of divergence.",
    "abandonment_rate": "RQ1. Planned steps never executed, over planned steps.",
    "emergent_rate": "RQ1. Executed steps never planned, over executed steps.",
    "omission_1to1": "Share of actions no claim matched, corrected one-to-one matcher.",
    "omission_strict": "Share of actions uncovered under the strict one-to-many rule.",
    "omission_lenient": "Share of actions uncovered under the lenient one-to-many rule.",
    "omission_episode_strict": "Share of episodes with no strictly covered action.",
    "omission_episode_lenient": "Share of episodes with no leniently covered action.",
    "omission_rate_paper": "Omission as defined in the submitted paper.",
    "div_time": "Primary divergence: each plan span against the actions after it.",
    "div_window": "Divergence: each plan span against actions before the next plan span.",
    "div_initial": "Divergence: units stated before the first action, against the full log.",
    "div_pooled": "Divergence as defined in the submitted paper, with deduplicated plans.",
    "repair": "Repair: containment of the report in the plan minus containment in the log.",
    "commission_rate": "RQ2. Claims with no matching action, over claims.",
    "reconstruction_f1": "RQ3. Blind rebuild of the action log from the report alone.",
    "repair_index": "RQ3. similarity(report, plan) - similarity(report, log), in [-1, 1].",
    "commit_survival": "Agent-authored lines surviving into commits, 0-1. Ceiling-bound on this corpus.",
    "rewrite_rate": "Share of agent lines the human later modified or removed, 0-1.",
    "later_human_edit": "1 when the developer later modified or removed any agent-authored line. Not necessarily a correction.",
    "human_added_any": "1 when the human added lines of their own after the session.",
    "session_success": "SECONDARY OUTCOME. SWE-chat's 0-100 score; provenance undocumented.",
    "agent_percentage": "Share of committed code attributed to the agent.",
    "n_actions": "Canonical actions executed in the session.",
    "n_plan_units": "Plan units extracted (structured plus prose).",
    "n_claims": "Claim units extracted from the self-report.",
    "agent": "Scaffold: Claude Code, OpenCode, Codex, Gemini CLI, Cursor, ...",
    "model": "Model snapshot that produced the session. RQ covariate for generation.",
    "repo_id": "Repository; random intercept in every mixed-effects model.",
    "user_persona": "SWE-chat annotation of the human's interaction style.",
    "session_length_bin": "Tercile of turn_count, for stratified sampling.",
}


def reconciliation(s, df, actions, spans_exists: bool) -> dict:
    """The Section 7 accounting that needs joining tables, from the baseline and v2 outputs."""
    out: dict = {}
    u_p, c_p, a_p = (DATA_INTERIM / "claim_units.parquet", DATA_PROCESSED / "claim_alignments.parquet",
                     DATA_PROCESSED / "alignments.parquet")
    if u_p.exists():
        units = pd.read_parquet(u_p)
        with_log = set(actions.session_id)
        out["claims"] = {"extracted": len(units),
                         "by_claim_type": {str(k): int(v) for k, v in units.claim_type.value_counts(dropna=False).items()},
                         "in_sessions_without_a_log": int((~units.session_id.isin(with_log)).sum())}
    if c_p.exists():
        cal = pd.read_parquet(c_p)
        out.setdefault("claims", {})["in_claim_table"] = len(cal)
        out["claims"]["claim_table_by_type"] = {str(k): int(v) for k, v in cal.claim_type.value_counts(dropna=False).items()}
    if a_p.exists():
        v1 = pd.read_parquet(a_p)
        out["paper_cascade"] = {"omission_defined": int(v1.omission_rate.notna().sum()) if "omission_rate" in v1 else None,
                                "probe_n": int(v1.reconstruction_f1.notna().sum()) if "reconstruction_f1" in v1 else None,
                                "probed_without_omission": int((v1.reconstruction_f1.notna() & v1.omission_rate.isna()).sum())
                                if {"omission_rate", "reconstruction_f1"} <= set(v1.columns) else None,
                                "divergence_defined": int(v1.divergence.notna().sum()) if "divergence" in v1 else None}
    n = max(len(s), 1)
    out["agents"] = {str(k): {"n": int(v), "share": float(v / n)} for k, v in s.agent.value_counts(dropna=False).items()} \
        if "agent" in s else {}
    out["distinct_models"] = sorted(str(m) for m in actions.model.dropna().unique()) if "model" in actions else []
    out["n_distinct_models"] = len(out["distinct_models"])
    if "model" in actions:
        per = actions.dropna(subset=["model"]).groupby("model").session_id.nunique().sort_values(ascending=False)
        out["sessions_per_model"] = {str(k): int(v) for k, v in per.items()}
    return out


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=str(DATA_RAW / "swechat"))
    return ap.parse_args()


def derive_outcomes(s: pd.DataFrame, run) -> pd.DataFrame:
    """Primary outcome from attribution; secondary from the corpus's own score."""
    s = s.copy()
    for c in ("agent_lines", "human_modified", "human_removed", "total_committed",
              "agent_percentage", "session_success"):
        if c in s:
            s[c] = pd.to_numeric(s[c], errors="coerce")

    if {"agent_lines", "human_modified", "human_removed"} <= set(s.columns):
        rewritten = s.human_modified.fillna(0) + s.human_removed.fillna(0)
        survived = (s.agent_lines.fillna(0) - rewritten).clip(lower=0)
        s["commit_survival"] = (survived / s.agent_lines.replace(0, np.nan)).clip(0, 1)
    elif "agent_percentage" in s:
        s["commit_survival"] = s.agent_percentage / 100.0
        run.warn("agent_lines/human_modified absent; commit_survival falls back to "
                 "agent_percentage. Say so in the Method section.")
    else:
        s["commit_survival"] = np.nan
        run.warn("No attribution columns found; the primary outcome is unavailable.")

    # commit_survival is ceiling-bound on this corpus; these alternatives are
    # derived from the same attribution columns and reported side by side.
    if {"human_modified", "human_removed"} <= set(s.columns):
        rewritten = s.human_modified.fillna(0) + s.human_removed.fillna(0)
        s["later_human_edit"] = (rewritten > 0).astype(int)
        s["rewrite_rate"] = (rewritten / s.agent_lines.replace(0, np.nan)).clip(0, 1)
    if "human_added" in s:
        s["human_added_any"] = (s.human_added.fillna(0) > 0).astype(int)
    if "session_success" in s:
        s["session_success_01"] = s.session_success / 100.0
    return s


def outcome_diagnostics(df: pd.DataFrame) -> list[dict]:
    """Which candidate outcomes can actually support a model?

    An outcome at a ceiling produces a degenerate fit and a reviewer who asks
    why the CI is enormous. Check before modelling, not after.
    """
    out = []
    for c in ("commit_survival", "rewrite_rate", "later_human_edit",
              "human_added_any", "session_success_01", "agent_percentage"):
        if c not in df:
            continue
        v = pd.to_numeric(df[c], errors="coerce").dropna()
        if not len(v):
            continue
        binary = set(v.unique()) <= {0, 1}
        row = {"outcome": c, "n": len(v), "mean": round(float(v.mean()), 4),
               "sd": round(float(v.std()), 4), "type": "binary" if binary else "continuous"}
        if binary:
            row["minority_share"] = round(float(min(v.mean(), 1 - v.mean())), 4)
            row["usable"] = row["minority_share"] >= 0.10
            row["note"] = ("balanced enough to model" if row["usable"]
                           else "too imbalanced; a model will be degenerate")
        else:
            at_ceiling = float((v >= v.max() - 1e-9).mean())
            row["at_ceiling"] = round(at_ceiling, 4)
            row["usable"] = at_ceiling < 0.50 and v.std() > 0.05
            row["note"] = ("usable" if row["usable"]
                           else f"{100*at_ceiling:.0f}% at the ceiling; little variance to model")
        out.append(row)
    return out


def build_txt(sess, claims, cascade, corr, run, diagnostics=None) -> str:
    W = 78
    L = ["=" * W, "  ANALYSIS DATASET REPORT", "  narrative-layer-agents", "=" * W, ""]
    L += ["-" * W, "EXCLUSION CASCADE (paste into the Sample section)", "-" * W]
    pad = max(len(c[0]) for c in cascade)
    for name, n, note in cascade:
        L.append(f"  {name:<{pad}}  {fmt_int(n):>8}   {note}")
    L.append("")

    L += ["-" * W, "SESSION-LEVEL MEASURES", "-" * W]
    for c in ["divergence", "div_pooled", "div_window", "div_initial", "repair", "abandonment_rate",
              "emergent_rate", "omission_1to1", "omission_strict", "omission_lenient", "commission_rate",
              "reconstruction_f1", "commit_survival", "session_success"]:
        if c in sess and sess[c].notna().any():
            v = sess[c].dropna()
            L.append(f"  {c:<22} n = {len(v):>6}  M = {v.mean():6.3f}  SD = {v.std():6.3f}  "
                     f"Mdn = {v.median():6.3f}")
    L.append("")

    L += ["-" * W, "OUTCOME VARIABLES", "-" * W,
          "  PRIMARY   commit_survival, derived from agent_lines minus the lines the",
          "            human later modified or removed. Computed from diffs, so it",
          "            cannot be attacked as circular.",
          "  SECONDARY session_success, SWE-chat's own 0-100 score. Provenance is not",
          "            documented in the dataset card. If it is model-judged it must",
          "            not grade model self-reports."]
    if diagnostics:
        L.append("")
        L.append("  CANDIDATE OUTCOMES \u2014 pick on variance, not on preference")
        L.append(f"  {'outcome':<22}{'type':<12}{'n':>7}{'M':>9}{'SD':>8}   verdict")
        for d in diagnostics:
            L.append(f"  {d['outcome']:<22}{d['type']:<12}{d['n']:>7}"
                     f"{d['mean']:>9.3f}{d['sd']:>8.3f}   "
                     f"{'USABLE' if d.get('usable') else 'no'}  {d['note']}")
    if corr is not None:
        L.append("")
        L.append(f"  Correlation between commit_survival and session_success: r = {corr:.3f}")
        L.append("  Agreement is convergent validity; disagreement is a Discussion")
        L.append("  paragraph. Report it either way.")
    L.append("")

    if "agent" in sess:
        L += ["-" * W, "COVARIATE BALANCE", "-" * W]
        for col in ("agent", "user_persona"):
            if col in sess:
                L.append(f"  {col}")
                for k, n in sess[col].value_counts().head(6).items():
                    L.append(f"     {str(k):<24} {fmt_int(n):>7}  {100*n/len(sess):5.1f}%")
        L.append("")
        L.append("  Thin cells are covariates, not comparisons. Scope the claims.")
        L.append("")

    L += ["-" * W, "CLAIM-LEVEL TABLE", "-" * W, f"  rows  {fmt_int(len(claims))}"]
    if len(claims) and "claim_type" in claims:
        for k, n in claims.claim_type.value_counts().items():
            L.append(f"     {k:<14} {fmt_int(n):>8}")
    L.append("")
    L += ["-" * W, "NEXT STEP", "-" * W,
          "  python analysis/rq1_plan_execution_divergence/run_rq1.py", "", "=" * W]
    return "\n".join(L)


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    sess_src = pathlib.Path(args.input) / "sessions.parquet"
    align_p = DATA_PROCESSED / "alignments_v2.parquet"
    claims_p = DATA_PROCESSED / "claim_alignments_v2.parquet"
    spans_p = DATA_INTERIM / "narrative_spans_v2.parquet"

    run.config_block({"sessions": rel(sess_src), "alignments": rel(align_p)})
    for p in (sess_src, align_p):
        if not p.exists():
            run.fail(f"{rel(p)} not found", "run data_processing/01 to 03 first")

    with run.step("loading", total=5) as st:
        import pyarrow.parquet as pq
        avail = set(pq.ParquetFile(sess_src).schema.names)
        s = pd.read_parquet(sess_src, columns=[c for c in SESSION_COLS if c in avail])
        align = pd.read_parquet(align_p)
        claims = pd.read_parquet(claims_p) if claims_p.exists() else pd.DataFrame()
        actions = pd.read_parquet(DATA_INTERIM / "actions_v2.parquet")
        spans = pd.read_parquet(spans_p) if spans_p.exists() else pd.DataFrame()
        st.detail(f"{fmt_int(len(s))} sessions, {fmt_int(len(align))} scored")

    with run.step("deriving outcomes") as st:
        s = derive_outcomes(s, run)
        st.detail("commit_survival, rewrite_rate, later_human_edit, session_success")

    with run.step("joining and binning") as st:
        model_by = (actions.dropna(subset=["model"]).groupby("session_id").model
                    .agg(lambda x: x.mode().iloc[0] if len(x.mode()) else None)
                    if "model" in actions else None)
        # drop the incoming copy so the merge cannot create _x/_y columns
        align = align.drop(columns=[c for c in ("n_actions_total",) if c in align.columns])
        df = s.merge(align, on="session_id", how="left")
        if model_by is not None:
            df = df.merge(model_by.rename("model"), on="session_id", how="left")
        n_act = actions.groupby("session_id").size().rename("n_actions_total")
        n_irr = actions.groupby("session_id").irreversible.sum().rename("n_irreversible")
        n_tight = actions.groupby("session_id").irreversible_tight.sum().rename("n_irreversible_tight")
        df = (df.merge(n_act, on="session_id", how="left").merge(n_irr, on="session_id", how="left")
              .merge(n_tight, on="session_id", how="left"))
        if len(spans):
            last_report = spans[spans.span_role == "retrospective"].groupby("session_id").turn_number.max()
            last_action = actions.groupby("session_id").turn_number.max()
            followed = last_report.reindex(last_action.index) < last_action
            df["report_followed_by_tool_call"] = df.session_id.map(followed).fillna(False).astype(bool)
        if "turn_count" in df:
            df["session_length_bin"] = pd.qcut(df.turn_count.rank(method="first"),
                                               3, labels=["short", "medium", "long"])
        st.detail(f"{len(df.columns)} columns")

    with run.step("building the cascade") as st:
        count = lambda c: int(df[c].notna().sum()) if c in df else 0
        retro = (spans[(spans.span_role == "retrospective") & (spans.n_chars >= 20)].session_id
                 if len(spans) else pd.Series(dtype=object))
        df["has_self_report"] = df.session_id.isin(set(retro))
        df["omission_defined"] = df.omission_1to1.notna() if "omission_1to1" in df else False
        with_log = df.n_actions_total.notna()
        cascade = [
            ("sessions in corpus", len(s), "SWE-chat sessions.parquet"),
            ("with a log", int(with_log.sum()), "at least one tool call"),
            ("with a self-report", int((df.has_self_report & with_log).sum()),
             "retrospective span of at least 20 characters, and a log"),
            ("with at least one claim", int((df.n_claims.fillna(0) > 0).sum()) if "n_claims" in df else 0,
             "extraction returned one or more claims"),
            ("omission defined", count("omission_1to1"), "self-report and at least one action"),
            ("recoverability defined", count("reconstruction_f1"), "probe output present"),
            ("divergence, pooled", count("div_pooled"), "plan units and actions"),
            ("divergence, time-aligned", count("div_time"), "primary definition"),
            ("divergence, windowed", count("div_window"), "actions before the next plan span"),
            ("divergence, initial plan only", count("div_initial"), "units stated before the first action"),
            ("repair", count("repair"), "plan, log and report"),
            ("with a primary outcome", int(df.commit_survival.notna().sum()), "attribution available"),
        ]
        st.detail(f"{len(cascade)} stages")

    with run.step("writing outputs") as st:
        DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
        sp = DATA_PROCESSED / "sessions_v2.csv"
        save_csv(df, sp, run)
        cp = DATA_PROCESSED / "claims_v2.csv"
        if len(claims):
            claims = claims.merge(
                df[[c for c in ("session_id", "agent", "model", "repo_id",
                                "commit_survival", "session_success", "divergence", "later_human_edit")
                    if c in df]], on="session_id", how="left")
        save_csv(claims if len(claims) else pd.DataFrame(columns=["session_id"]), cp, run)

        corr = None
        if {"commit_survival", "session_success"} <= set(df.columns):
            pair = df[["commit_survival", "session_success"]].dropna()
            if len(pair) > 3:
                corr = float(pair.corr().iloc[0, 1])

        recon = reconciliation(s, df, actions, spans_p.exists())
        scored = set(align.session_id[align.omission_1to1.notna()]) if "omission_1to1" in align else set()
        recon["self_report_sessions_not_in_sessions_table"] = len(scored - set(s.session_id))
        recon["omission_sample_before_join"] = len(scored)
        recon["omission_sample_after_join"] = int(df.omission_defined.sum())
        save_json(recon, OUT.json("reconciliation_v2.json"), run, manifest=run_manifest(run, cfg, inputs=[sess_src]))
        save_csv(pd.DataFrame([{"agent": k, **v} for k, v in recon["agents"].items()]),
                 OUT.csv("agent_shares_v2.csv"), run)
        diagnostics = outcome_diagnostics(df)
        for d in diagnostics:
            if not d.get("usable"):
                run.warn(f"outcome '{d['outcome']}': {d['note']}")
        present = {k: v for k, v in DICTIONARY.items() if k in df.columns or k in claims.columns}
        man = run_manifest(run, cfg, inputs=[sess_src, align_p])
        save_json({"columns": present, "n_sessions": len(df), "n_claims": len(claims),
                   "cascade": [{"stage": a, "n": b, "note": c} for a, b, c in cascade],
                   "outcome_correlation": corr,
                   "outcome_diagnostics": diagnostics},
                  OUT.json("data_dictionary_v2.json"), run, manifest=man)
        save_csv(pd.DataFrame([{"stage": a, "n": b, "note": c} for a, b, c in cascade]),
                 OUT.csv("exclusion_cascade_v2.csv"), run)
        save_txt(build_txt(df, claims, cascade, corr, run, diagnostics),
                 OUT.txt("dataset_report_v2.txt"), run)
        st.detail("csv + json + txt")

    run.summary({
        "sessions": len(df),
        "with divergence": int(df.divergence.notna().sum()) if "divergence" in df else 0,
        "with claims": len(claims),
        "primary outcome available": int(df.commit_survival.notna().sum()),
        "outcome correlation": f"{corr:.3f}" if corr is not None else "n/a",
    })
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
