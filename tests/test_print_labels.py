"""Tests for the print labels."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.print_labels import FINE, MAPPING, MEASURE, STEP, contrast_label, label, matcher_label, step_label  # noqa: E402


def test_brief_labels():
    assert label("strict") == "Rule, strict" and label("lenient") == "Rule, lenient" and label("j1") == "Model matcher"
    assert FINE["vcs.remote"] == "Pushes and pull requests" and FINE["irreversible"] == "Destructive commands"
    assert label("N2") == "Cross-session swap" and label("J3b") == "Log and task reports" and label("J2") == "Report-only reader"
    assert STEP["8"] == "Time-aligned divergence (final)"


def test_step_and_contrast_labels():
    assert step_label("2b primary text mapper (inflected, leftmost cue)") == "2b Inflection-aware typing"
    assert step_label("unknown step") == "unknown step"
    assert contrast_label("omission (J1) ~ later_human_edit") == "Omission (Model matcher) and a later human edit"


def test_mapping_has_no_internal_name_as_label():
    internal = {"J1", "J2", "J3a", "J3b", "N1", "N2", "orig6", "shell6"}
    assert not any(v in internal for _, _, v in MAPPING)


def test_matcher_labels_mark_the_primary():
    assert matcher_label("lenient", "lenient") == "Rule, lenient (primary)" and matcher_label("j1", "lenient") == "Model matcher"
    assert MEASURE["action omission (lenient)"] == "Action omission (Rule, lenient)"
    assert MEASURE["consequential none covered (j1)"] == "No consequential action covered (Model matcher)"
    assert contrast_label("scaffold: omission (lenient, primary)") == "Scaffold: omission (Rule, lenient, primary)"
    assert contrast_label("scaffold: omission (J1, sensitivity)") == "Scaffold: omission (Model matcher)"
