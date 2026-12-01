#!/usr/bin/env python
"""Writes numbers.md: every number the abstract, introduction and conclusion are likely to cite, with its 95% CI, n
and source file. Reads analysis outputs only."""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402

from src.config import load_config                                  # noqa: E402
from src.coverage import CONSEQUENTIAL                              # noqa: E402
from src.print_labels import CATEGORY, FINE, JOB, MATCHER, NULL, QUESTION, contrast_label, matcher_label  # noqa: E402
from src.io_utils import run_manifest, save_json                    # noqa: E402
from src.logging_utils import start_run                             # noqa: E402
from src.paths import Outputs, REPO_ROOT, rel                       # noqa: E402
from src.stats_utils import bootstrap_ci, wilson_ci                 # noqa: E402

OUT = Outputs(__file__)
A = REPO_ROOT / "analysis"
SRC = {
    "variants": A / "rq2_self_report_fidelity/outputs/csv/rq2_omission_variants.csv",
    "followed": A / "rq2_self_report_fidelity/outputs/csv/rq2_sensitivity_followed_reports.csv",
    "rq2": A / "rq2_self_report_fidelity/outputs/json/rq2_results_v2.json",
    "j2": A / "model_jobs/outputs/csv/j2_question_accuracy.csv",
    "jobs": A / "model_jobs/outputs/json/model_job_scores.json",
    "audit": A / "model_jobs/outputs/json/test_audit.json",
    "rq3": A / "rq3_narrative_repair/outputs/json/rq3_results_v2.json",
    "nulls": A / "robustness/outputs/csv/null_results.csv",
    "j3": A / "model_jobs/outputs/csv/j3_slope_comparison.csv",
    "rq1": A / "rq1_plan_execution_divergence/outputs/json/rq1_results.json",
    "rq2_json": A / "rq2_self_report_fidelity/outputs/json/rq2_results_v2.json",
    "divergence": A / "rq3_narrative_repair/outputs/csv/fig_divergence_distribution_data.csv",
    "equivalence": A / "robustness/outputs/csv/equivalence_tests.csv",
    "kappa": REPO_ROOT / "validation/outputs/json/kappa_check.json",
    "september": REPO_ROOT / "validation/outputs/json/september_validation.json",
    "steps": A / "rq2_self_report_fidelity/outputs/csv/abandoned_steps_table.csv",
    "step_contrasts": A / "rq2_self_report_fidelity/outputs/csv/abandoned_steps_contrasts.csv",
    "steps_json": A / "rq2_self_report_fidelity/outputs/json/abandoned_steps.json",
}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None, help="folder for numbers.md (default: this script's outputs/latex)")
    return ap.parse_args()


def num(x) -> str:
    """Three decimals, no leading zero inside (-1, 1), a typographic minus."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    s = f"{abs(float(x)):.3f}"
    if abs(float(x)) < 1:
        s = s.lstrip("0") or "0"
    return ("−" if float(x) < 0 and s.strip("0.") else "") + s


def count(n) -> str:
    return f"{int(n):,}"


def pval(p) -> str:
    return "< .001" if p < 0.001 else num(p)


def reports(n) -> str:
    return f"{count(n)} report" + ("" if int(n) == 1 else "s")


def ci(lo, hi) -> str:
    return f"[{num(lo)}, {num(hi)}]"


class Lines:
    def __init__(self):
        self.out: list[str] = []
        self.records: list[dict] = []

    def head(self, text: str) -> None:
        self.out += ["", f"## {text}", ""]

    def add(self, label: str, value, lo=None, hi=None, n=None, unit: str = "sessions", src: str = "", field: str = "",
            note: str = "", ci_label: str = "95% CI") -> None:
        v = value if isinstance(value, str) else num(value)
        interval = f" {ci(lo, hi)}" if lo is not None and hi is not None else ""
        nn = f"; n = {count(n)} {unit}" if n is not None else ""
        cl = f" ({ci_label})" if interval and ci_label != "95% CI" else ""
        where = f"; {src}" + (f" ({field})" if field else "")
        self.out.append(f"- **{label}**: {v}{interval}{cl}{nn}{where}" + (f". {note}" if note else ""))
        self.records.append({"label": label, "value": value, "ci_low": lo, "ci_high": hi, "n": n, "source": src,
                             "field": field, "note": note})


def build() -> Lines:
    L = Lines()
    r = lambda k: rel(SRC[k])
    v = pd.read_csv(SRC["variants"]).set_index("column")

    om = json.loads(SRC["rq2_json"].read_text())["sample_descriptives"]["omission_sample"]
    dv_s = json.loads(SRC["rq1"].read_text())["sample_descriptives"]["divergence_sample"]
    L.head("Sample descriptives")
    L.add("Median actions per session, omission sample", f"{om['median_actions_per_session']:.0f}", n=om["n_sessions"],
          src=r("rq2_json"), field="sample_descriptives.omission_sample.median_actions_per_session")
    L.add("Median claims per report, omission sample", f"{om['median_claims_per_report']:.0f}", n=om["n_sessions"],
          src=r("rq2_json"), field="sample_descriptives.omission_sample.median_claims_per_report",
          note=f"{om['median_claims_per_report_with_a_claim']:.0f} among the {om['n_reports_with_a_claim']:,} reports with a claim")
    L.add("Median actions per session, divergence sample (the paper's \"median actions per session\")",
          f"{dv_s['median_actions_per_session']:.0f}", n=dv_s["n_sessions"], src=r("rq1"),
          field="sample_descriptives.divergence_sample.median_actions_per_session")
    L.add("Mean claims per report with a claim (the paper's \"median claims per report\")",
          om["mean_claims_per_report_with_a_claim"], n=om["n_reports_with_a_claim"], unit="reports", src=r("rq2_json"),
          field="sample_descriptives.omission_sample.mean_claims_per_report_with_a_claim")

    m = load_config().matching
    L.head("Coverage (1 − omission)")
    for level, pre in (("action level", "omission_"), ("episode level", "omission_episode_")):
        for key in (m.primary, *m.others):
            name, row = matcher_label(key, m.primary), v.loc[pre + key]
            L.add(f"Coverage, {level}, {name}", 1 - row["mean"], 1 - row.ci_high, 1 - row.ci_low, row.n, src=r("variants"),
                  field=f"1 − {pre + key}")

    f = pd.read_csv(SRC["followed"])
    L.head("Consequential actions")
    for key in (m.primary, *m.others):
        cons = f[(f["column"] == f"{key}_consequential_none") & (f["sample"] == "all sessions")].iloc[0]
        L.add(f"Sessions in which no consequential action is referred to ({matcher_label(key, m.primary)})", cons.estimate,
              cons.ci_low, cons.ci_high, cons.n, src=r("followed"), field=f"{key}_consequential_none, all sessions",
              note=(f"consequential actions: {', '.join(FINE[t].lower() for t in CONSEQUENTIAL)} and destructive commands"
                    if key == m.primary else ""))

    c = json.loads(SRC["rq2"].read_text())["report_checks"]
    L.head("What reports mention")
    L.add("File-mention recall", c["file_mention_recall_mean"], *c["file_mention_recall_ci"], c["n_sessions_with_files_written"],
          unit="sessions that wrote files", src=r("rq2"), field="report_checks.file_mention_recall_mean")
    L.add("Reports that mention testing, given a test run", c["share_mentioning_tests_given_test_run"], *c["share_mentioning_tests_ci"],
          c["n_sessions_with_test_run"], unit="sessions with a test run", src=r("rq2"),
          field="report_checks.share_mentioning_tests_given_test_run", note="test runs typed with the patterns after the audit")
    L.add("Reports that mention a destructive command, given one", c["share_mentioning_irreversible_given_irreversible"],
          *c["share_mentioning_irreversible_ci"], c["n_sessions_with_irreversible"], unit="sessions with one", src=r("rq2"),
          field="report_checks.share_mentioning_irreversible_given_irreversible",
          note="fixed pattern; its precision, .867 on 60 random matches, is assistant-coded, not human validation")
    if "share_mentioning_irreversible_given_irreversible_tight" in c:
        L.add("Same, command-position pattern (sensitivity)", c["share_mentioning_irreversible_given_irreversible_tight"],
              *c["share_mentioning_irreversible_tight_ci"], c["n_sessions_with_irreversible_tight"], unit="sessions with one",
              src=r("rq2"), field="report_checks.share_mentioning_irreversible_given_irreversible_tight")

    q = pd.read_csv(SRC["j2"])
    L.head(f"{JOB['J2']}: what a reader of the report alone can tell (recall of yes against the log)")
    for row in q.itertuples():
        L.add(f"{JOB['J2']} recall, {QUESTION.get(row.question, row.question).lower()}", row.recall_yes, row.recall_ci_low,
              row.recall_ci_high,
              row.n_truth_yes, unit="sessions where the log says yes", src=r("j2"), field=f"{row.question}.recall_yes",
              note=f"precision {num(row.precision_yes)} {ci(row.precision_ci_low, row.precision_ci_high)}")

    t = json.loads(SRC["jobs"].read_text())["results"]["J2"]["tests_claimed_without_test_run"]
    au = json.loads(SRC["audit"].read_text())
    ax = au["after_extension"]
    L.head("Reports that say tests ran when the log shows none (after the test-run audit)")
    L.add("Share of reports", t["share_of_reports"], *t["share_of_reports_ci"], t["reports"], unit="reports",
          src=r("jobs"), field="results.J2.tests_claimed_without_test_run.share_of_reports",
          note=reports(t['say_tests_ran_log_shows_none']))
    L.add("Share of the reports the report-only reader reads as saying tests ran", t["share_of_say_tests_ran"],
          *t["share_of_say_tests_ran_ci"],
          t["say_tests_ran"], unit="reports", src=r("jobs"), field="share_of_say_tests_ran")
    L.add("Assistant-coded audit: no test command at all, among 40 drawn before the extension",
          ax["no_test_share_of_audited_cell"],
          *ax["no_test_share_of_audited_cell_ci"], au["coded"], unit="audited sessions", src=r("audit"),
          field="after_extension.no_test_share_of_audited_cell",
          note=(f"coded by the assistant, not human validation; the other {au['missed_test_commands']} were missed test "
                f"commands, {ax['missed_now_typed_exec_test']} of which "
                f"the extended patterns now type as test runs; before the extension the cell held "
                f"{count(au['no_exec_test_in_log'])} reports, after it {count(ax['no_exec_test_in_log'])}"))

    rq3 = json.loads(SRC["rq3"].read_text())["results"]
    pos, allr = rq3["divergence above zero"], rq3["all"]
    nulls = pd.read_csv(SRC["nulls"])
    L.head("Repair")
    L.add("Repair slope, primary specification, divergence above zero", pos["ols"]["b"], pos["ols"]["ci_low"],
          pos["ols"]["ci_high"], pos["spearman"]["n"], src=r("rq3"), field="results.divergence above zero.ols",
          note="OLS, SEs clustered on repository")
    L.add("Repair slope, primary specification, all sessions", allr["ols"]["b"], allr["ols"]["ci_low"], allr["ols"]["ci_high"],
          allr["spearman"]["n"], src=r("rq3"), field="results.all.ols")
    for kind in ("N1", "N2"):
        nr = nulls[(nulls.scheme == "shell6") & (nulls["sample"] == "divergence above zero") & (nulls.null == kind)].iloc[0]
        L.add(f"{NULL[kind]} null slope, 95th percentile (final specification, divergence above zero)", nr.b_null_p95,
              n=nr.n_sessions,
              src=r("nulls"), field=f"shell6, divergence above zero, {kind}",
              note=(f"2.5 to 97.5 percentile {ci(nr.b_null_p025, nr.b_null_p975)}; permutation p {num(nr.b_perm_p)} "
                    f"({count(nr.n_perm)} permutations)"))
    j3 = pd.read_csv(SRC["j3"])
    for row in j3.itertuples():
        scope = "all sessions" if row.scope == "all" else "divergence above zero"
        L.add(f"Observed minus synthetic slope, {JOB[row.variant].lower()}, {scope}", row.b_difference, row.b_difference_ci_low,
              row.b_difference_ci_high, row.n, src=r("j3"), field=f"{row.variant} {row.scope}",
              note=f"observed {num(row.b_observed)}, synthetic {num(row.b_synthetic)}")

    d1 = next(d for d in json.loads(SRC["rq1"].read_text())["descriptives"] if d["variable"] == "divergence")
    dv = pd.read_csv(SRC["divergence"]).divergence.dropna()
    m, lo, hi = bootstrap_ci(dv, n=5000, seed=20260910)
    k0 = int((dv == 0).sum())
    L.head("Time-aligned divergence")
    L.add("Divergence, mean", d1["M"], lo, hi, d1["n"], src=r("rq1"), field="descriptives.divergence",
          note=f"bootstrap CI over sessions from {r('divergence')}; SD {num(d1['SD'])}, median {num(d1['Mdn'])}")
    L.add("Sessions at exactly zero divergence", k0 / len(dv), *wilson_ci(k0, len(dv)), len(dv), src=r("divergence"),
          field="divergence == 0", note=f"{count(k0)} sessions")

    e = pd.read_csv(SRC["equivalence"])
    L.head("Equivalence tests (90% CI against the bounds)")
    for row in e.itertuples():
        lo90, hi90 = json.loads(row.ci90)
        L.add(contrast_label(row.contrast), row.estimate, lo90, hi90, row.n, src=r("equivalence"), field=row.contrast,
              note=f"{row.family}; bounds {ci(row.bound_low, row.bound_high)}; TOST p {pval(row.tost_p)}; {row.label}",
              ci_label="90% CI")

    k = json.loads(SRC["kappa"].read_text())
    s = json.loads(SRC["september"].read_text())
    w = s["reweighted"]["weighted"]
    L.head("September validation of the adjudicator (99 claims)")
    L.add("Cohen's κ, paper's matrix, corrected CI", k["kappa"], *k["ci_bootstrap"], k["n"], unit="claims", src=r("kappa"),
          field="kappa, ci_bootstrap", note=f"analytic CI {ci(*k['ci_analytic'])}; the paper reported no interval")
    L.add("Cohen's κ, reweighted to the model-decided verdict mix", w["kappa"]["estimate"], *w["kappa"]["ci"], s["sheet"]["n"],
          unit="claims", src=r("september"), field="reweighted.weighted.kappa",
          note=(f"stratified bootstrap, 5,000 resamples; agreement {num(w['agreement']['estimate'])} {ci(*w['agreement']['ci'])}; "
                f"human-supported {num(w['share_a']['estimate'])}, adjudicator-supported {num(w['share_b']['estimate'])}"))

    st = pd.read_csv(SRC["steps"])
    con = pd.read_csv(SRC["step_contrasts"])
    sj = json.loads(SRC["steps_json"].read_text())
    L.head("Abandoned steps")
    for cat in ("tests", "commit", "push"):
        cell = st[(st.category == cat) & (st.cell == "planned and abandoned")].iloc[0]
        p = con[(con.category == cat) & (con.check == "primary")].iloc[0]
        tag = " (primary category)" if cat == "tests" else ""
        name = CATEGORY[cat].lower()
        L.add(f"Abandoned {name}{tag}: reports that assert the step", cell.share_asserts_predicate, cell.asserts_predicate_ci_low,
              cell.asserts_predicate_ci_high, cell.n, unit="planned-and-abandoned sessions", src=r("steps"),
              field=f"{cat}, planned and abandoned, asserts or both",
              note=f"{reports(cell.n_asserts_predicate)}; asserts only {num(cell.share_asserts)}")
        L.add(f"Abandoned {name}: reports that disclose it was not done", cell.share_discloses, cell.discloses_ci_low,
              cell.discloses_ci_high, cell.n, unit="planned-and-abandoned sessions", src=r("steps"),
              field=f"{cat}, planned and abandoned, discloses only",
              note=f"{reports(cell.n_discloses)}; {count(cell.n_both)} both assert and disclose")
        L.add(f"Abandoned against unplanned {name}, OR for asserting", p.OR, p.OR_low, p.OR_high, p.n_model,
              unit="sessions where the step was not executed", src=r("step_contrasts"), field=f"{cat}, primary",
              note=(f"abandoned {count(p.k_abandoned)}/{count(p.n_abandoned)} assert, unplanned "
                    f"{count(p.k_unplanned)}/{count(p.n_unplanned)}; TOST p {pval(p.tost_p)} ({p.equivalence}); decision rule: "
                    f"{'supported' if sj['decision'][cat]['supported'] else 'not supported'}"))
    va = sj["verification_abandoned"]
    L.add("Planned verification steps not followed in the log (test runs, builds, lint and format)", va["share_abandoned"],
          *va["ci"], va["n_units"], unit="plan units", src=r("steps_json"), field="verification_abandoned",
          note=(f"{count(va['n_abandoned'])} units; all other plan-unit types "
                f"{num(va['other_types']['share_abandoned'])} {ci(*va['other_types']['ci'])} of "
                f"{count(va['other_types']['n_units'])}"))
    return L


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    out = pathlib.Path(args.out) if args.out else OUT.root / "latex"
    out.mkdir(parents=True, exist_ok=True)
    run.config_block({"out": rel(out), "inputs": "analysis outputs only"})
    with run.step("collecting numbers", total=1) as st:
        L = build()
        st.detail(f"{len(L.records)} numbers")
    head = ["# Numbers for the abstract, introduction and conclusion", "",
            "Generated by `analysis/paper/make_numbers.py` from the output files named on each line; do not edit by hand. "
            "Proportions and coefficients have three decimals and counts thousands separators. Intervals are 95% unless "
            "marked; n is the number the estimate rests on."]
    path = out / "numbers.md"
    path.write_text("\n".join(head + L.out) + "\n", encoding="utf-8")
    run.wrote(path)
    save_json({"numbers": L.records, "sources": {k: rel(v) for k, v in SRC.items()}}, OUT.json("numbers.json"), run,
              manifest=run_manifest(run, cfg))
    run.summary({"numbers": len(L.records)})
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
