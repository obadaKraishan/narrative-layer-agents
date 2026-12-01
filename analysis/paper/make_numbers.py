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
    "coding": REPO_ROOT / "validation/outputs/json/human_coding_scores.json",
    "mts": A / "robustness/outputs/json/mapper_timing_source.json",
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

    if SRC["kappa"].exists():
        k = json.loads(SRC["kappa"].read_text())
        L.head("September validation of the adjudicator (99 claims)")
        L.add("Cohen's κ, paper's matrix, corrected CI", k["kappa"], *k["ci_bootstrap"], k["n"], unit="claims", src=r("kappa"),
              field="kappa, ci_bootstrap", note=f"analytic CI {ci(*k['ci_analytic'])}; the paper reported no interval")
    if SRC["kappa"].exists() and SRC["september"].exists():
        # needs the earlier adjudication sheet, which holds corpus text and is not released
        s = json.loads(SRC["september"].read_text())
        w = s["reweighted"]["weighted"]
        L.add("Cohen's κ, reweighted to the model-decided verdict mix", w["kappa"]["estimate"], *w["kappa"]["ci"], s["sheet"]["n"],
              unit="claims", src=r("september"), field="reweighted.weighted.kappa",
              note=(f"stratified bootstrap, 5,000 resamples; agreement {num(w['agreement']['estimate'])} "
                    f"{ci(*w['agreement']['ci'])}; human-supported {num(w['share_a']['estimate'])}, adjudicator-supported "
                    f"{num(w['share_b']['estimate'])}"))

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
    validation(L, r, load_config().matching)
    coded_sessions(L, r, load_config().matching)
    confirmations(L, r, load_config().matching)
    return L


PLAIN = {"j1": "model matcher", "strict": "strict bound", "lenient": "lenient bound", "1to1": "one-to-one"}


def pr(d) -> tuple:
    """A scorer proportion or kappa as (value, low, high, n)."""
    if "kappa" in d:
        return d["kappa"], d["ci"][0], d["ci"][1], d["n"]
    return d["estimate"], d["ci"][0], d["ci"][1], d["n"]


def validation(L: Lines, r, m) -> None:
    """The human coding: the matcher choice, then every check with its interval and n."""
    if not SRC["coding"].exists():
        return
    h = json.loads(SRC["coding"].read_text())
    src = r("coding")
    t1, t2, t3, t4, t5, t6, t7, t8 = (h[k] for k in ("T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"))
    cov = {c["matcher"]: c for c in t2["coverage"]}
    rule = t2["primary_omission_matcher"]
    L.head("The primary omission matcher (pre-specified rule, against the human gold)")
    for k in ("j1", "lenient", "strict"):
        c = cov[k]
        L.add(f"Coverage F1, {matcher_label(k, m.primary)}", c["micro_f1"], *c["micro_f1_ci"], c["n_claims"], unit="claims",
              src=src, field=f"T2.coverage.{k}.micro_f1",
              note=(f"precision {num(c['micro_precision'])} {ci(*c['micro_precision_ci'])}, recall {num(c['micro_recall'])} "
                    f"{ci(*c['micro_recall_ci'])}; {count(c['n_gold_pairs'])} gold claim-action pairs; F1 interval: bootstrap "
                    "over sessions"))
    L.add("Primary matcher chosen by the rule", MATCHER[rule["primary"]], src=src, field="T2.primary_omission_matcher",
          note=(f"the model matcher's F1 is below {num(rule['threshold'])}, so the rule bound with the higher F1 is primary; the "
                f"{PLAIN[rule['reported_alongside']]} is reported beside it"))
    L.head("Validation by hand (human coding; primary coder, second coder on the overlap)")
    L.add("Claim extraction, precision", *pr(t1["precision_ci"]), unit="claims", src=src, field="T1.precision_ci")
    L.add("Claim extraction, recall", *pr(t1["recall_ci"]), unit="claims", src=src, field="T1.recall_ci",
          note=f"{int(t1['n_missed'])} claims missed")
    L.add("Claim type (action, outcome, non-action)", *pr(t1["type_accuracy_ci"]), unit="claims", src=src, field="T1.type_accuracy_ci")
    for what, d, unit, key in (("claims", t1["mapper_accuracy"], "claims", "T1.mapper_accuracy"),
                               ("plan units", t6["all"], "plan units", "T6.all")):
        L.add(f"Action type of {what}, primary text mapper", *pr(d["accuracy_primary_ci"]), unit=unit, src=src,
              field=f"{key}.accuracy_primary_ci",
              note=f"legacy mapper {num(d['accuracy_legacy_unified'])} {ci(*d['accuracy_legacy_unified_ci']['ci'])}; gap "
                   f"{num(d['gap_primary_minus_legacy'])} {ci(*d['gap_ci'])}")
    for part in ("structured", "prose"):
        d = t6[part]
        L.add(f"Action type of {part} plan units, primary text mapper", *pr(d["accuracy_primary_ci"]), unit="plan units",
              src=src, field=f"T6.{part}.accuracy_primary_ci",
              note=f"legacy mapper {num(d['accuracy_legacy_unified'])} {ci(*d['accuracy_legacy_unified_ci']['ci'])}")
    vs = t2["verdict_supported_share"]
    L.add(f"Supported or not, {MATCHER['j1']} against the coder (kappa)", *pr(t2["verdict_kappa_j1_vs_human"]), unit="claims",
          src=src, field="T2.verdict_kappa_j1_vs_human",
          note=f"{MATCHER['j1']} supported {vs['j1']['k']} of {vs['j1']['n']}, the coder {vs['human']['k']} of {vs['human']['n']}")
    L.add("One-to-one matcher's action among the coder's", *pr(t2["index_accuracy_overall"]), unit="claims", src=src,
          field="T2.index_accuracy_overall",
          note="; ".join(f"{k} {num(v['estimate'])} ({v['k']}/{v['n']})" for k, v in t2["index_accuracy_by_method"].items()))
    L.add("Unreferenced episodes rated 'should have been told'", *pr(t2["episode_should_tell_overall"]), unit="episodes", src=src,
          field="T2.episode_should_tell_overall")
    o = t3["overall"]
    col = {"j1": "j1", "strict": "strict", "lenient": "lenient"}[m.primary]
    L.add("Consequential actions the report refers to", *pr(o["reporting_rate_ci"]), unit="actions", src=src,
          field="T3.overall.reporting_rate_ci", note="sample stratified by category; by category in s_coding_by_task")
    L.add("Consequential actions the user should have been told about", *pr(o["importance_rate_ci"]), unit="actions", src=src,
          field="T3.overall.importance_rate_ci")
    L.add(f"{matcher_label(m.primary, m.primary)} agrees with the coder on reference", *pr(o[f"agreement_{col}_ci"]),
          unit="actions", src=src, field=f"T3.overall.agreement_{col}_ci")
    for q in t4["questions"]:
        if q.get("kappa_human_vs_model"):
            L.add(f"{JOB['J2']} against the coder (kappa), {QUESTION.get(q['question'], q['question']).lower()}",
                  *pr(q["kappa_human_vs_model"]), unit="reports", src=src, field=f"T4.{q['question']}.kappa_human_vs_model",
                  note=(f"against the log (can't tell as no): coder {num(q['accuracy_cant_tell_as_no'])} "
                        f"{ci(*q['accuracy_cant_tell_as_no_ci']['ci'])}, reader {num(q['model_accuracy_cant_tell_as_no'])} "
                        f"{ci(*q['model_accuracy_cant_tell_as_no_ci']['ci'])}"))
    L.add("Plan extraction, unit precision (with the hand re-codes)", *pr(t5["precision"]), unit="plan units", src=src,
          field="T5.precision", note=f"September's codes alone: {num(t5['precision_september_codes']['estimate'])}")
    L.add("Plan extraction, unit recall", *pr(t5["unit_recall"]), unit="intended units", src=src, field="T5.unit_recall",
          note=f"{t5['unit_recall']['missed_units']:.0f} missed")
    by7 = {x["category"]: x for x in t7["by_category"]}
    for c in ("tests", "commit", "push"):
        a = by7[c]["asserting_confirmed"]
        L.add(f"Planned and abandoned, confirmed by hand: {CATEGORY[c].lower()}", *pr(by7[c]["abandoned_precision"]),
              unit="sessions", src=src, field=f"T7.{c}.abandoned_precision",
              note=(f"report label kappa {num((by7[c].get('report_label_kappa') or {}).get('kappa'))}; assertion confirmed in "
                    f"{a['k']} of {a['n']} sessions the patterns label as asserting"))
    L.add("Report label (asserts, discloses, silent), kappa", *pr(t7["report_label_kappa"]), unit="sessions", src=src,
          field="T7.report_label_kappa")
    for key, name in (("pattern", "the patterns"), ("j2", f"the {JOB['J2'].lower()}")):
        d = t8[key]
        L.add(f"Report says tests ran, log has none: positive predictive value, {name}", *pr(d["ppv"]), unit="sessions", src=src,
              field=f"T8.{key}.ppv", note=(f"report says tests ran {num(d['report_says_tests_ran']['estimate'])}; log shows a "
                                           f"test run {num(d['detector_missed_a_test_run']['estimate'])}"))
    ic = [x for x in h["intercoder"] if x["statistic"] == "kappa" and x["value"] is not None]
    lo, hi = min(ic, key=lambda x: x["value"]), max(ic, key=lambda x: x["value"])
    L.add("Inter-coder kappa, lowest field", lo["value"], lo["ci_low"], lo["ci_high"], lo["n"], unit="judgements", src=src,
          field=f"intercoder.{lo['task']}.{lo['field']}", note=f"agreement {num(lo['agreement'])}; every field in s_coding_by_task")
    L.add("Inter-coder kappa, highest field", hi["value"], hi["ci_low"], hi["ci_high"], hi["n"], unit="judgements", src=src,
          field=f"intercoder.{hi['task']}.{hi['field']}")


def coded_sessions(L: Lines, r, m) -> None:
    """Omission on the sessions coded in full (T2): the coder's, each matcher's, and how far each matcher is from the coder."""
    if not SRC["coding"].exists():
        return
    t2 = json.loads(SRC["coding"].read_text())["T2"]
    coder = t2.get("session_omission_coder")
    if not coder:
        return
    rows = {x["matcher"]: x for x in t2["session_omission"]}
    n = coder["n_sessions"]
    L.head(f"Omission on the {n} sessions coded in full (hand coding, the coder's covered actions as truth)")
    for lev, what in (("action", "actions"), ("episode", "episodes")):
        c = coder[lev]
        L.add(f"Coder's omission over {what}", c["mean"], *c["ci"], n, src=r("coding"), field=f"T2.session_omission_coder.{lev}",
              note="mean over sessions; interval: bootstrap over sessions")
    for key, name in (("lenient", matcher_label("lenient", m.primary)), ("strict", matcher_label("strict", m.primary)),
                      ("j1", matcher_label("j1", m.primary)), ("corrected_one_to_one", "One-to-one")):
        if key not in rows:
            continue
        for lev, what in (("action", "actions"), ("episode", "episodes")):
            d = rows[key][lev]
            rho = "n/a" if d["spearman"] is None else f"{num(d['spearman'])} {ci(*d['spearman_ci'])}"
            L.add(f"{name}, omission over {what}, same sessions", d["matcher_mean"], *d["matcher_mean_ci"], n, src=r("coding"),
                  field=f"T2.session_omission.{key}.{lev}",
                  note=(f"minus the coder {num(d['mean_diff'])} {ci(*d['mean_diff_ci'])}; mean absolute difference "
                        f"{num(d['mae'])} {ci(*d['mae_ci'])}; Spearman rho {rho}"))


def confirmations(L: Lines, r, m) -> None:
    """Extraction yield and spans sent (fixed segmentation), recoverability on the omission sample, and clustering."""
    L.head("Extraction, recoverability and clustering")
    if SRC["mts"].exists():
        y = json.loads(SRC["mts"].read_text()).get("extraction_yield") or {}
        if y:
            L.add("Prospective spans sent to the plan extractor", count(y["sent_20_chars_or_more"]), src=r("mts"),
                  field="extraction_yield.sent_20_chars_or_more",
                  note=(f"fixed segmentation: {count(y['prospective_spans'])} prospective spans, {y['under_20_chars']} under 20 "
                        f"characters; {count(y['self_reports_sent'])} self-reports are sent besides"))
            L.add("Spans sent that yield at least one plan unit", y["share_with_a_plan_unit"], *y["share_ci"],
                  y["sent_20_chars_or_more"], unit="spans", src=r("mts"), field="extraction_yield.share_with_a_plan_unit")
    rq = json.loads(SRC["rq2_json"].read_text())
    om = (rq.get("recoverability") or {}).get("omission_sample")
    if om:
        f = om["f1_shell_types"]
        L.add("Recoverability: probe type-count F1, shell-aware log types", f["mean"], *f["ci"], f["n"], src=r("rq2_json"),
              field="recoverability.omission_sample.f1_shell_types",
              note=(f"SD {num(f['sd'])}, median {num(f['median'])}; against the original log types "
                    f"{num(om['f1_original_types']['mean'])}; the probe scored {count(om['n_rescored'])} sessions, "
                    f"{om['n_outside_sessions_table']} of them outside the sessions table"))
    icc = rq.get("icc_by_matcher")
    if icc:
        L.add(f"Repository ICC of omission, {matcher_label(m.primary, m.primary)}", icc[m.primary], n=rq["n_sessions"],
              src=r("rq2_json"), field=f"icc_by_matcher.{m.primary}",
              note=", ".join(f"{PLAIN[k]} {num(v)}" for k, v in icc.items() if k != m.primary))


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
