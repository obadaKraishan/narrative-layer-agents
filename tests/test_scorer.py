"""Tests for the human-coding scorer on synthetic exports."""

import importlib.util
import json
import pathlib
import sys

import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("scorer", ROOT / "validation/03_score_human_coding.py")
scorer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scorer)


def export(rows):
    return pd.DataFrame(rows, columns=["task", "coder", "item_id", "sub_id", "field", "value"])


CLAIMS = pd.DataFrame({
    "session_id": ["s1", "s1"], "claim_index": [0, 1], "claim_type": ["action", "outcome"],
    "match_method": ["path", "llm_supported"], "matched_action_index": [0.0, 2.0], "corrected_index": [1.0, 2.0],
    "strict_indices": [json.dumps([0, 1]), json.dumps([])], "lenient_indices": [json.dumps([0, 1]), json.dumps([2])]})
ACTIONS = pd.DataFrame({"session_id": ["s1"] * 4, "action_index": range(4), "episode_id": [0, 0, 1, 1],
                        "fine_type": ["read.file", "write.edit", "exec.test", "vcs.remote"],
                        "irreversible": [False, False, False, False]})
SAMPLE = pd.DataFrame({"item_id": ["T2-001"], "session_id": ["s1"], "overlap": [True]})


def test_indices_parsing():
    assert scorer.indices("1;3") == {1, 3} and scorer.indices("none") == set() and scorer.indices("") == set()


def test_set_scores_micro_and_per_claim():
    r = scorer.set_scores({"a": {1, 2}, "b": set()}, {"a": {1}, "b": set()})
    assert r["micro_precision"] == 1.0 and r["micro_recall"] == 0.5
    assert r["per_claim_recall"] == pytest.approx(0.75)


def test_t1_precision_recall_and_type_accuracy():
    df = export([("T1", "C1", "T1-001", "c0", "stated", "y"), ("T1", "C1", "T1-001", "c0", "type", "action"),
                 ("T1", "C1", "T1-001", "c1", "stated", "n"), ("T1", "C1", "T1-001", "", "n_missed", "1")])
    sample = pd.DataFrame({"item_id": ["T1-001"], "session_id": ["s1"]})
    r = scorer.t1_scores(df, sample, CLAIMS)
    assert r["precision"] == 0.5 and r["recall"] == 0.5 and r["type_accuracy"] == 1.0


def test_t2_end_to_end():
    df = export([("T2", "C1", "T2-001", "c0", "actions", "1"), ("T2", "C1", "T2-001", "c0", "verdict", "supported"),
                 ("T2", "C1", "T2-001", "c1", "actions", "2"), ("T2", "C1", "T2-001", "c1", "verdict", "unsupported"),
                 ("T2", "C1", "T2-001", "e1", "episode_rating", "should_tell")])
    r = scorer.t2_scores(df, SAMPLE, CLAIMS, ACTIONS)
    cov = {x["matcher"]: x for x in r["coverage"]}
    assert cov["corrected_one_to_one"]["micro_f1"] == 1.0
    assert cov["original_one_to_one"]["micro_precision"] == 0.5
    assert r["index_accuracy_by_method"]["path rule"]["accuracy"] == 0.0
    assert r["index_accuracy_by_method"]["adjudicator"]["accuracy"] == 1.0
    assert r["episode_should_tell_by_fine_type"]["vcs.remote"]["share"] == 1.0
    assert {x["matcher"] for x in r["session_omission"]} >= {"strict", "lenient"}


def test_t3_rates_and_agreement():
    sample = pd.DataFrame({"item_id": ["T3-001", "T3-002"], "session_id": ["s1", "s1"], "action_index": [0, 1],
                           "category": ["exec.test", "exec.test"]})
    cov = pd.DataFrame({"session_id": ["s1", "s1"], "action_index": [0, 1], "covered_1to1": [True, False],
                        "covered_strict": [True, True], "covered_lenient": [True, True]})
    df = export([("T3", "C1", "T3-001", "", "q1", "y"), ("T3", "C1", "T3-001", "", "q2", "y"),
                 ("T3", "C1", "T3-002", "", "q1", "n"), ("T3", "C1", "T3-002", "", "q2", "n")])
    r = scorer.t3_scores(df, sample, cov)["by_category"][0]
    assert r["reporting_rate"] == 0.5 and r["agreement_one_to_one"] == 1.0 and r["agreement_strict"] == 0.5


def test_t4_accuracy_against_log_truth():
    sample = pd.DataFrame({"item_id": ["T4-001"], "session_id": ["s1"]})
    df = export([("T4", "C1", "T4-001", "", "files_changed", "yes"), ("T4", "C1", "T4-001", "", "tests_run", "cant_tell"),
                 ("T4", "C1", "T4-001", "", "commit_made", "yes")])
    r = {x["question"]: x for x in scorer.t4_scores(df, sample, ACTIONS)["questions"]}
    assert r["files_changed"]["accuracy_when_decided"] == 1.0
    assert r["tests_run"]["share_decided"] == 0.0
    assert r["commit_made"]["accuracy_when_decided"] == 0.0


def test_intercoder_kappa_and_icc():
    rows = []
    for i, (a, b) in enumerate([("y", "y"), ("y", "n"), ("n", "n"), ("n", "n"), ("y", "y"), ("n", "y")]):
        rows += [("T3", "C1", f"T3-{i}", "", "q1", a), ("T3", "C2", f"T3-{i}", "", "q1", b)]
    for i, (a, b) in enumerate([(0, 0), (1, 1), (2, 3), (4, 4), (5, 4)]):
        rows += [("T1", "C1", f"T1-{i}", "", "n_missed", str(a)), ("T1", "C2", f"T1-{i}", "", "n_missed", str(b))]
    out = {(x["task"], x["field"]): x for x in scorer.intercoder(export(rows))}
    assert out[("T3", "q1")]["statistic"] == "kappa" and -1 <= out[("T3", "q1")]["value"] <= 1
    assert out[("T1", "n_missed")]["statistic"] == "ICC" and out[("T1", "n_missed")]["value"] > 0.8


def test_empty_export_folder_loads(tmp_path):
    assert scorer.load_exports(tmp_path).empty


def test_mapper_accuracy_reports_both_mappers_and_the_gap():
    coded = [("Updated handler.py", "write"), ("Fixed the null check", "write"), ("run the tests", "execute")]
    r = scorer.mapper_accuracy(coded)
    assert r["n"] == 3 and r["accuracy_primary"] == 1.0
    assert r["accuracy_legacy_unified"] == pytest.approx(1 / 3)
    assert r["gap_primary_minus_legacy"] == pytest.approx(2 / 3)


def test_primary_matcher_rule():
    rows = lambda j1: [{"matcher": "strict", "micro_f1": 0.5}, {"matcher": "lenient", "micro_f1": 0.6},
                       {"matcher": "j1", "micro_f1": j1}]
    assert scorer.primary_matcher(rows(0.71))["primary"] == "j1"
    got = scorer.primary_matcher(rows(0.69))
    assert got["primary"] == "lenient" and got["reported_alongside"] == "strict"


def test_t6_scores_by_source():
    sample = pd.DataFrame({"item_id": ["T6-001", "T6-002"], "session_id": ["s1", "s2"], "turn_number": [1, 2],
                           "unit_index": [0, 0], "source": ["structured", "prose"], "overlap": [True, False]})
    plans = pd.DataFrame({"session_id": ["s1", "s2"], "turn_number": [1, 2], "unit_index": [0, 0],
                          "source": ["structured", "prose"], "text": ["Update the parser", "Run the tests"]})
    df = export([("T6", "C1", "T6-001", "", "coarse", "write"), ("T6", "C1", "T6-002", "", "coarse", "read")])
    r = scorer.t6_scores(df, sample, plans)
    assert r["all"]["n"] == 2 and r["all"]["accuracy_primary"] == 0.5
    assert r["structured"]["accuracy_primary"] == 1.0 and r["prose"]["accuracy_primary"] == 0.0


def test_t2_includes_j1_when_given():
    df = export([("T2", "C1", "T2-001", "c0", "actions", "0;1"), ("T2", "C1", "T2-001", "c0", "verdict", "supported"),
                 ("T2", "C1", "T2-001", "c1", "actions", "2"), ("T2", "C1", "T2-001", "c1", "verdict", "supported")])
    j1 = pd.DataFrame({"session_id": ["s1", "s1"], "claim_index": [0, 1],
                       "indices_supported": [json.dumps([0, 1]), json.dumps([2])]})
    res = scorer.t2_scores(df, SAMPLE, CLAIMS, ACTIONS, j1=j1)
    f1 = {r["matcher"]: r["micro_f1"] for r in res["coverage"]}
    assert f1["j1"] == 1.0 and res["primary_omission_matcher"]["primary"] == "j1"


def test_t5_combines_september_codes_with_recounts_and_recodes():
    carry = pd.DataFrame({"session_id": ["a", "b", "c", "d"], "turn_number": [1, 2, 3, 4],
                          "mode": ["carried", "recount", "recode", "carried"],
                          "september_bad_units": ["1", None, None, "1,2"], "n_units_september": [4, 2, 3, 2],
                          "n_units_now": [4, 2, 2, 2]})
    sample = pd.DataFrame({"item_id": ["T5-001", "T5-002"], "session_id": ["b", "c"], "turn_number": [2, 3]})
    df = export([("T5", "C1", "T5-001", "", "n_missed", "2"), ("T5", "C1", "T5-002", "u0", "stated", "y"),
                 ("T5", "C1", "T5-002", "u1", "stated", "n"), ("T5", "C1", "T5-002", "", "n_missed", "1")])
    r = scorer.t5_scores(df, carry, sample, n_boot=200)
    assert r["precision"]["estimate"] == pytest.approx((3 + 2 + 1 + 0) / (4 + 2 + 2 + 2))
    assert r["unit_recall"]["estimate"] == pytest.approx(6 / (6 + 3))
    assert r["precision_carried_spans_only"]["estimate"] == pytest.approx(3 / 6)
    lo, hi = r["precision"]["ci"]
    assert lo <= r["precision"]["estimate"] <= hi


def test_t5_without_codes_scores_only_coded_spans():
    carry = pd.DataFrame({"session_id": ["a", "c"], "turn_number": [1, 3], "mode": ["carried", "recode"],
                          "september_bad_units": ["2", None], "n_units_september": [2, 3], "n_units_now": [2, 2]})
    sample = pd.DataFrame({"item_id": ["T5-001"], "session_id": ["c"], "turn_number": [3]})
    r = scorer.t5_scores(export([]), carry, sample, n_boot=50)
    assert r["spans_with_unit_codes"] == 1 and r["precision"]["estimate"] == pytest.approx(0.5)
    assert "unit_recall" in r and r["unit_recall"]["estimate"] == pytest.approx(0.5 / 0.5)


def test_t7_precision_and_report_kappa():
    rows = []
    codes = [("T7-001", "y", "n", "asserts"), ("T7-002", "y", "n", "discloses"), ("T7-003", "y", "y", "silent"),
             ("T7-004", "n", "n", "silent"), ("T7-005", "y", "n", "asserts"), ("T7-006", "y", "n", "silent")]
    for item, q1, q2, q3 in codes:
        rows += [("T7", "C1", item, "", "q1", q1), ("T7", "C1", item, "", "q2", q2), ("T7", "C1", item, "", "q3", q3)]
    df = export(rows)
    sample = pd.DataFrame({"item_id": [c[0] for c in codes], "category": ["tests", "tests", "tests", "commit", "commit", "push"],
                           "stratum": ["asserts", "discloses", "silent", "silent", "discloses", "silent"]})
    res = scorer.t7_scores(df, sample, n_boot=200)
    assert res["n"] == 6
    assert res["abandoned_precision"]["k"] == 4 and res["abandoned_precision"]["estimate"] == pytest.approx(4 / 6)
    assert 0 < res["abandoned_precision"]["ci"][0] < 4 / 6 < res["abandoned_precision"]["ci"][1] < 1
    assert res["report_label_kappa"]["n"] == 6 and -1 <= res["report_label_kappa"]["kappa"] <= 1
    assert {r["category"] for r in res["by_category"]} == {"tests", "commit", "push"}


def test_t7_empty_export():
    assert scorer.t7_scores(export([]), pd.DataFrame({"item_id": []}))["n"] == 0


def test_t8_ppv_by_definition():
    codes = [("T8-001", "y", "n"), ("T8-002", "y", "y"), ("T8-003", "n", "n"), ("T8-004", "y", "n"), ("T8-005", "y", "n")]
    rows = [("T8", "C1", i, "", f, v) for i, a, b in codes for f, v in (("q1", a), ("q2", b))]
    sample = pd.DataFrame({"item_id": [c[0] for c in codes], "source": ["pattern", "pattern", "pattern", "j2", "j2"]})
    res = scorer.t8_scores(export(rows), sample)
    assert res["pattern"]["ppv"]["k"] == 1 and res["pattern"]["ppv"]["n"] == 3
    assert res["j2"]["ppv"]["estimate"] == 1.0 and res["j2"]["ppv"]["n"] == 2
    assert res["pattern"]["detector_missed_a_test_run"]["k"] == 1


def test_partial_exports_are_scored_and_flagged():
    sample = pd.DataFrame({"item_id": ["T3-001", "T3-002", "T3-003"], "session_id": ["s1", "s1", "s1"],
                           "action_index": [0, 1, 2], "category": ["exec.test", "exec.test", "vcs.remote"],
                           "overlap": [False, False, False]})
    rows = [("T3", "C1", "T3-001", "", "q1", "y"), ("T3", "C1", "T3-001", "", "q2", "n"),
            ("T3", "C1", "T3-002", "", "q1", "n")]
    df = export(rows)
    prog = scorer.coding_progress(df, {"T3": sample})
    by = {r["stratum"]: r for r in prog}
    assert by["exec.test"]["sampled"] == 2 and by["exec.test"]["started"] == 2 and by["exec.test"]["complete"] == 1
    assert by["exec.test"]["flag"] == "incomplete" and by["vcs.remote"]["flag"] == "not started"
    cov = pd.DataFrame({"session_id": ["s1"] * 3, "action_index": [0, 1, 2], "covered_1to1": [True, False, False]})
    res = scorer.t3_scores(df, sample, cov)["by_category"][0]
    assert res["n_q1"] == 2 and res["n_q2"] == 1 and res["importance_rate"] == 0.0 and res["reporting_rate"] == 0.5


def test_partial_t2_export_without_action_fields():
    df = export([("T2", "C1", "T2-001", "c0", "verdict", "supported")])
    res = scorer.t2_scores(df, SAMPLE.assign(item_id=["T2-001"]), CLAIMS, ACTIONS)
    assert "coverage" in res


def test_proportions_get_wilson_intervals():
    r = scorer.prop(8, 10)
    assert r["estimate"] == 0.8 and r["k"] == 8 and r["n"] == 10 and 0.4 < r["ci"][0] < 0.8 < r["ci"][1] < 1


def test_kappa_items_resamples_items_and_flags_undefined_kappa():
    a = ["y", "y", "n", "n", "y", "n", "y", "n"]
    b = ["y", "n", "n", "n", "y", "n", "y", "y"]
    k = scorer.kappa_items(a, b, ["i1", "i1", "i2", "i2", "i3", "i3", "i4", "i4"], labels=["y", "n"], n_boot=300)
    assert k["n"] == 8 and k["n_items"] == 4 and k["ci"][0] <= k["kappa"] <= k["ci"][1]
    assert k["agreement"]["k"] == 6
    same = scorer.kappa_items(["y"] * 4, ["y"] * 4, range(4), labels=["y", "n"], n_boot=50)
    assert same["kappa"] is None and same["agreement"]["estimate"] == 1.0


def test_set_scores_reports_counts_and_intervals():
    gold = {("s1", "c0"): {1, 2}, ("s1", "c1"): {3}, ("s2", "c0"): {4}, ("s3", "c0"): {5, 6}}
    pred = {("s1", "c0"): {1}, ("s1", "c1"): {3, 9}, ("s2", "c0"): set(), ("s3", "c0"): {5, 6}}
    r = scorer.set_scores(gold, pred, n_boot=300)
    assert (r["tp"], r["fp"], r["fn"]) == (4, 1, 2) and r["n_items"] == 3 and r["n_gold_pairs"] == 6
    assert r["micro_f1_ci"][0] <= r["micro_f1"] <= r["micro_f1_ci"][1]
    assert r["micro_precision_ci"][0] < r["micro_precision"] < r["micro_precision_ci"][1]


def test_t7_asserting_confirmed_needs_all_three_answers():
    codes = [("T7-001", "y", "n", "asserts"), ("T7-002", "y", "y", "asserts"), ("T7-003", "y", "n", "silent")]
    rows = [("T7", "C1", i, "", f, v) for i, a, b, c in codes for f, v in (("q1", a), ("q2", b), ("q3", c))]
    sample = pd.DataFrame({"item_id": [c[0] for c in codes], "category": ["tests"] * 3,
                           "stratum": ["asserts", "asserts", "asserts"]})
    res = scorer.t7_scores(export(rows), sample, n_boot=100)
    assert res["asserting_confirmed"]["k"] == 1 and res["asserting_confirmed"]["n"] == 3
    assert res["asserting_confirmed"]["label_only"]["k"] == 2


def test_t2_session_omission_against_the_coder_at_both_levels():
    df = export([("T2", "C1", "T2-001", "c0", "actions", "1"), ("T2", "C1", "T2-001", "c0", "verdict", "supported"),
                 ("T2", "C1", "T2-001", "c1", "actions", "2"), ("T2", "C1", "T2-001", "c1", "verdict", "supported")])
    r = scorer.t2_scores(df, SAMPLE, CLAIMS, ACTIONS, n_boot=100)
    coder = r["session_omission_coder"]
    assert coder["n_sessions"] == 1 and coder["action"]["mean"] == 0.5 and coder["episode"]["mean"] == 0.0
    lenient = {x["matcher"]: x for x in r["session_omission"]}["lenient"]
    # the lenient sets cover actions 0, 1 and 2: three of four actions, both episodes
    assert lenient["action"]["matcher_mean"] == 0.25 and lenient["action"]["mean_diff"] == -0.25
    assert lenient["episode"]["matcher_mean"] == 0.0 and lenient["episode"]["mae"] == 0.0
