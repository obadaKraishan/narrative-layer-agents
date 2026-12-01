#!/usr/bin/env python
"""Writes the released results folder: session-level numeric measures and the aggregate tables. No corpus text."""

from __future__ import annotations

import argparse
import pathlib
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402

from src.config import load_config                                  # noqa: E402
from src.io_utils import run_manifest, save_json                    # noqa: E402
from src.logging_utils import start_run                             # noqa: E402
from src.paths import DATA_PROCESSED, Outputs, REPO_ROOT            # noqa: E402

OUT = Outputs(__file__)
TEXT_LIMIT = 1_000_000
FLAGS = ["zero_claim_report", "omission_at_floor", "has_test_run", "mentions_testing", "has_irreversible",
         "mentions_irreversible", "has_irreversible_tight", "mentions_irreversible_tight"]
# Corpus metadata that identifies people or repositories, or is not a measure, stays out.
DROP = {"repo_id", "user_id", "agent", "strategy", "user_persona", "created_at", "model", "session_length_bin"}
TABLES = [
    "data_processing/outputs/csv/exclusion_cascade_v2.csv", "data_processing/outputs/csv/fine_type_distribution.csv",
    "data_processing/outputs/csv/parser_retyping.csv", "data_processing/outputs/csv/irreversible_regex_counts.csv",
    "analysis/rq1_plan_execution_divergence/outputs/csv/rq1_descriptives.csv",
    "analysis/rq1_plan_execution_divergence/outputs/csv/rq1_model_coefficients.csv",
    "analysis/rq2_self_report_fidelity/outputs/csv/rq2_omission_variants.csv",
    "analysis/rq2_self_report_fidelity/outputs/csv/rq2_omission_by_fine_type.csv",
    "analysis/rq2_self_report_fidelity/outputs/csv/rq2_session_level_type_omission.csv",
    "analysis/rq2_self_report_fidelity/outputs/csv/rq2_length_tercile_ci.csv",
    "analysis/rq2_self_report_fidelity/outputs/csv/rq2_sensitivity_followed_reports.csv",
    "analysis/rq2_self_report_fidelity/outputs/csv/abandoned_steps_table.csv",
    "analysis/rq2_self_report_fidelity/outputs/csv/abandoned_steps_contrasts.csv",
    "analysis/rq2_self_report_fidelity/outputs/csv/abandonment_profile.csv",
    "analysis/rq2_self_report_fidelity/outputs/csv/abandoned_steps_patterns.csv",
    "analysis/rq3_narrative_repair/outputs/csv/rq3_descriptives_v2.csv",
    "analysis/rq3_narrative_repair/outputs/csv/rq3_models_v2.csv", "analysis/rq3_narrative_repair/outputs/csv/rq3_zero_divergence_v2.csv",
    "analysis/robustness/outputs/csv/waterfall.csv", "analysis/robustness/outputs/csv/category_scheme_results.csv",
    "analysis/robustness/outputs/csv/null_results.csv", "analysis/robustness/outputs/csv/timing_variants.csv",
    "analysis/robustness/outputs/csv/timing_and_text_log_nulls.csv", "analysis/robustness/outputs/csv/source_variants.csv",
    "analysis/robustness/outputs/csv/source_variant_nulls.csv", "analysis/robustness/outputs/csv/repair_text_typed_log.csv",
    "analysis/robustness/outputs/csv/equivalence_tests.csv", "analysis/robustness/outputs/csv/scaffold_strata.csv",
    "analysis/robustness/outputs/csv/model_family_strata.csv", "analysis/robustness/outputs/csv/text_type_changes.csv",
    "analysis/model_jobs/outputs/csv/j2_question_accuracy.csv", "analysis/model_jobs/outputs/csv/j3_slope_comparison.csv",
    "validation/outputs/csv/t2_matcher_coverage.csv", "validation/outputs/csv/intercoder_agreement.csv",
    "validation/outputs/csv/coding_progress.csv",
]
RESCORED = REPO_ROOT / "analysis/rq2_self_report_fidelity/outputs/csv/rq2_recoverability_rescored.csv"
STEP_COLS = [f"{c}_{k}" for c in ("tests", "commit", "push") for k in ("planned", "executed")]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(REPO_ROOT / "results"), help="the results folder to write")
    return ap.parse_args()


def _flag(s: pd.Series) -> pd.Series:
    return s.map({True: 1, False: 0, "True": 1, "False": 0, 1: 1, 0: 0}).astype(float)


def sessions_table() -> pd.DataFrame:
    s = pd.read_csv(DATA_PROCESSED / "sessions_v2.csv", low_memory=False)
    out = s[["session_id"]].copy()
    out["is_claude_code"] = (s.agent == "Claude Code").astype(int)
    for c in s.columns:
        if c in DROP or c == "session_id":
            continue
        if c in FLAGS:
            out[c] = _flag(s[c])
        elif pd.api.types.is_bool_dtype(s[c]):
            out[c] = s[c].astype(int)
        elif pd.api.types.is_numeric_dtype(s[c]):
            out[c] = s[c]
    if RESCORED.exists():
        # the probe's F1 against the shell-aware log types; reconstruction_f1 is against the original types
        rs = pd.read_csv(RESCORED, usecols=["session_id", "f1_shell_types"])
        out = out.merge(rs.rename(columns={"f1_shell_types": "reconstruction_f1_shell_types"}), on="session_id", how="left")
    j1 = pd.read_parquet(DATA_PROCESSED / "j1_sessions.parquet")
    out = out.merge(j1[[c for c in j1.columns if c.startswith("omission") or c == "session_id"]], on="session_id", how="left")
    j2 = pd.read_parquet(DATA_PROCESSED / "j2_answers.parquet").drop_duplicates("session_id", keep="last")
    j2 = j2[["session_id", "oversight_recall", "j2_file_recall"]].rename(
        columns={"oversight_recall": "reader_oversight_recall", "j2_file_recall": "reader_file_recall"})
    out = out.merge(j2, on="session_id", how="left")
    steps = pd.read_parquet(DATA_PROCESSED / "abandoned_steps_sessions.parquet")
    st = steps[["session_id"]].copy()
    for c in ("tests", "commit", "push"):
        st[f"{c}_planned"] = steps[f"{c}_planned"].astype(int)
        st[f"{c}_executed"] = steps[f"{c}_executed"].astype(int)
        st[f"{c}_report_asserts"] = steps[f"{c}_label"].isin(["asserts", "both"]).astype(int)
        st[f"{c}_report_discloses"] = steps[f"{c}_label"].isin(["discloses", "both"]).astype(int)
    return out.merge(st, on="session_id", how="left")


def text_bytes(df: pd.DataFrame) -> int:
    txt = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    return int(sum(df[c].astype(str).str.len().sum() for c in txt))


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    out = pathlib.Path(args.out)
    run.config_block({"out": str(out.name), "tables": len(TABLES)})
    with run.step("session measures", total=1) as st:
        sess = sessions_table()
        bad = [c for c in sess.columns if c != "session_id" and not pd.api.types.is_numeric_dtype(sess[c])]
        if bad:
            run.fail(f"non-numeric session columns: {bad}", "keep only numeric measures")
        out.mkdir(parents=True, exist_ok=True)
        (out / "tables").mkdir(exist_ok=True)
        sess.to_csv(out / "sessions.csv", index=False)
        st.detail(f"{len(sess):,} sessions, {len(sess.columns) - 1} measures")
    checks = [{"file": "sessions.csv", "rows": len(sess), "text_bytes": text_bytes(sess)}]
    with run.step("aggregate tables", total=1) as st:
        for t in TABLES:
            src = REPO_ROOT / t
            if not src.exists():
                run.warn(f"{t} not found; skipped")
                continue
            shutil.copyfile(src, out / "tables" / src.name)
            checks.append({"file": f"tables/{src.name}", "rows": len(pd.read_csv(src)),
                           "text_bytes": text_bytes(pd.read_csv(src))})
        st.detail(f"{len(checks) - 1} tables")
    over = [c for c in checks if c["text_bytes"] > TEXT_LIMIT]
    if over:
        run.fail(f"text fields over 1 MB in {[c['file'] for c in over]}", "drop the text columns")
    pd.DataFrame(checks).to_csv(out / "text_field_check.csv", index=False)
    save_json({"files": checks, "text_limit_bytes": TEXT_LIMIT, "session_columns": list(sess.columns)},
              OUT.json("results_manifest.json"), run, manifest=run_manifest(run, cfg))
    run.summary({"sessions": len(sess), "tables": len(checks) - 1,
                 "largest text field total (bytes)": max(c["text_bytes"] for c in checks)})
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
