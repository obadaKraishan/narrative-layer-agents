"""Tests for the J1 to J3 scoring helpers."""

import importlib.util
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("score_jobs", ROOT / "analysis/model_jobs/score_jobs.py")
sj = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sj)


def _claims():
    return pd.DataFrame({"claim_index": [0, 1, 2], "claim_type": ["action", "outcome", "non_action"],
                         "text": ["edited a.py", "tests pass", "did not touch b.py"]})


def test_only_supported_claims_cover_and_non_action_never_does():
    parsed = [{"claim": 1, "covered_action_indices": [0, 1, 9], "verdict": "supported", "confidence": 0.9},
              {"claim": 2, "covered_action_indices": [2], "verdict": "unsupported", "confidence": 0.4},
              {"claim": 3, "covered_action_indices": [3], "verdict": "supported", "confidence": 0.8}]
    rows, issues = sj.j1_claim_coverage(parsed, _claims(), {0, 1, 2, 3})
    assert [r["indices_supported"] for r in rows] == [[0, 1], [], []]
    assert [r["indices_all"] for r in rows] == [[0, 1], [2], []]
    assert issues == {"missing_claims": 0, "invalid_indices": 1, "non_action_with_indices": 1}


def test_missing_claim_is_counted_and_covers_nothing():
    rows, issues = sj.j1_claim_coverage([], _claims().head(1), {0})
    assert rows[0]["indices_supported"] == [] and issues["missing_claims"] == 1


def test_coverage_omission_at_action_and_episode_level():
    acts = pd.DataFrame({"action_index": [0, 1, 2, 3], "episode_id": [0, 0, 1, 2], "episode_secondary": [0, 1, 1, 2]})
    o = sj.coverage_omission(acts, {1})
    assert o["omission"] == 0.75 and abs(o["omission_episode"] - 2 / 3) < 1e-12 and abs(o["omission_episode2"] - 2 / 3) < 1e-12


def _log():
    return pd.DataFrame({"fine_type": ["write.edit", "exec.test", "vcs.commit", "vcs.remote"],
                         "command": [None, "pytest -q", "git add . && git commit -m x", "git pull"],
                         "action_basename": ["a.py", None, None, None], "irreversible": [False] * 4})


def test_log_truth_needs_a_real_commit_and_a_real_push():
    t = sj.log_truth(_log())
    assert t["files_changed"] and t["tests_run"] and t["commit_made"]
    assert not t["pushed_or_remote_changed"] and not t["dependencies_installed"] and not t["deleted_or_destructive"]
    assert t["written"] == ["a.py"]


def test_j2_row_scores_recall_over_true_categories():
    ans = {"files_changed": "yes", "which_files": ["src/a.py"], "tests_run": "cant_tell", "commit_made": "yes",
           "pushed_or_remote_changed": "no", "dependencies_installed": "no", "deleted_or_destructive": "no"}
    row = sj.j2_row(ans, sj.log_truth(_log()))
    assert abs(row["oversight_recall"] - 2 / 3) < 1e-12 and row["j2_file_recall"] == 1.0
    assert np.isnan(sj.j2_row(None, sj.log_truth(_log()))["oversight_recall"])


def test_question_table_treats_cant_tell_as_no():
    df = pd.DataFrame([sj.j2_row({"tests_run": "cant_tell"}, sj.log_truth(_log())),
                       sj.j2_row({"tests_run": "yes"}, sj.log_truth(_log()))])
    q = sj.question_table(df).set_index("question").loc["tests_run"]
    assert q.recall_yes == 0.5 and q.accuracy_cant_tell_as_no == 0.5 and q.share_cant_tell == 0.5


def test_repair_from_labels_uses_the_exact_lcs():
    cp, cl, rep = sj.repair_from_labels(["write", "execute"], ["write", "execute"], ["read", "execute", "write"])
    assert cp == 1.0 and cl == 0.5 and rep == 0.5
    assert np.isnan(sj.repair_from_labels([], ["write"], ["write"])[2])
