"""Tests for what reports say about tests, commits and pushes."""

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.report_statements import (  # noqa: E402
    BROAD_CUES, LOG_COMMIT, LOG_PUSH, asserts, label, matches, pattern_table, sentences,
)


@pytest.mark.parametrize("text,category,expected", [
    ("I ran the tests and all 14 pass.", "tests", "asserts"),
    ("All tests are green.", "tests", "asserts"),
    ("12 tests pass.", "tests", "asserts"),
    ("The test suite passed.", "tests", "asserts"),
    ("Specs are green.", "tests", "asserts"),
    ("I did not run the tests.", "tests", "discloses"),
    ("Tests were not run because the database was down.", "tests", "discloses"),
    ("I couldn’t execute the test suite locally.", "tests", "discloses"),
    ("Updated the handler. I ran the tests. I did not run the e2e specs.", "tests", "both"),
    ("Updated the handler and fixed the typo.", "tests", "silent"),
    ("I added tests for the parser.", "tests", "silent"),
    ("I didn't run the server.", "tests", "silent"),
    ("The build succeeded.", "tests", "silent"),
    ("Committed the changes as abc1234.", "commit", "asserts"),
    ("Created a commit with the fix.", "commit", "asserts"),
    ("See commit 9f2c1d7 for details.", "commit", "asserts"),
    ("I haven't committed anything yet.", "commit", "discloses"),
    ("The changes are ready to commit.", "commit", "silent"),
    ("Pushed the branch to origin.", "push", "asserts"),
    ("Opened a PR with the changes.", "push", "asserts"),
    ("Merged pull request into main.", "push", "asserts"),
    ("See PR #42.", "push", "asserts"),
    ("Created the new pr helper.", "push", "silent"),
    ("The branch is not pushed.", "push", "discloses"),
    ("I did not push the branch.", "push", "discloses"),
    ("Ready for review.", "push", "silent"),
])
def test_labels(text, category, expected):
    assert label(text, category) == expected


def test_negated_sentence_is_not_an_assertion():
    m = matches("I did not run the tests.", "tests")
    assert m.asserting == [] and m.disclosing == ["I did not run the tests."]


def test_asserts_counts_both():
    assert asserts("asserts") and asserts("both") and not asserts("discloses") and not asserts("silent")


def test_sentence_split_keeps_lines_and_stops():
    assert sentences("Done.\n- ran tests\nAll good! Next") == ["Done.", "- ran tests", "All good!", "Next"]


@pytest.mark.parametrize("cmd,commit,push", [
    ("git add -A && git commit -m x", True, False), ("git -C repo commit -m x", True, False),
    ("git -c user.name=x commit --amend", True, False), ("git add .", False, False),
    ("git push origin main", False, True), ("git -C repo push", False, True), ("gh pr create --fill", False, True),
    ("gh pr merge 3 --squash", False, True), ("gh pr view 3", False, False), ("git pull", False, False),
    ("git commit -m x && git push", True, True),
])
def test_log_patterns(cmd, commit, push):
    assert bool(LOG_COMMIT.search(cmd)) is commit and bool(LOG_PUSH.search(cmd)) is push


def test_broad_cues():
    assert BROAD_CUES["tests"].search("npm run verify") and BROAD_CUES["tests"].search("git checkout -b x")
    assert BROAD_CUES["push"].search("gh pr list") and BROAD_CUES["push"].search("gh -R a/b pr view")
    assert not BROAD_CUES["push"].search("gh issue list") and BROAD_CUES["commit"].search("git commit")


def test_pattern_table_lists_everything():
    rows = pattern_table()
    assert {r["category"] for r in rows} == {"tests", "commit", "push"}
    assert any(r["kind"] == "broad non-execution cue" for r in rows)
