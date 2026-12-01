"""Print labels: the names tables and figures show in place of internal ones.

The paper never shows an internal name. Every table, figure and numbers file takes its labels from here, and the
supplement prints MAPPING so a reader can match a label to the code.
"""

from __future__ import annotations

__all__ = ["MATCHER", "FINE", "STEP", "NULL", "JOB", "SCHEME", "TIMING", "SOURCE", "QUESTION", "MEASURE", "CATEGORY",
           "label", "step_label", "contrast_label", "matcher_label", "MAPPING"]

MATCHER = {"one-to-one": "One-to-one", "1to1": "One-to-one", "one_to_one": "One-to-one", "strict": "Rule, strict",
           "lenient": "Rule, lenient", "j1": "Model matcher", "J1": "Model matcher",
           "strict_ps": "Rule, strict, with path segments"}
FINE = {"write.edit": "File edits", "write.create": "New files", "write.delete": "File deletions", "vcs.commit": "Commits",
        "vcs.remote": "Pushes and pull requests", "exec.install": "Dependency installs", "exec.test": "Test runs",
        "exec.build": "Builds", "exec.lint": "Lint and format", "exec.run": "Other commands",
        "irreversible": "Destructive commands", "consequential": "Any consequential action",
        "consequential set": "Any consequential action", "read.file": "File reads", "read.search": "Searches",
        "read.vcs": "Git status, diffs and logs", "network": "Web requests", "orchestrate": "Task tracking",
        "irreversible (command position)": "Destructive commands, command-position pattern", "other": "Other actions"}
STEP = {"0": "Initial analysis", "1": "Exact LCS", "2a": "Lexical typing, unified", "2b": "Inflection-aware typing",
        "3": "Segmentation fix", "4": "Plan de-duplication", "5": "Omission sample fix", "6": "One-to-one matcher fixes",
        "7": "Shell-aware log types", "8": "Time-aligned divergence (final)"}
NULL = {"N1": "Within-report shuffle", "N2": "Cross-session swap"}
JOB = {"J1": "Model matcher", "J2": "Report-only reader", "J3a": "Log-only reports", "J3b": "Log and task reports"}
SCHEME = {"shell6": "Shell-aware types (final)", "shell6_legacy_mapper": "Lexical typing", "orig6": "Original six types",
          "fine": "Fine types", "fine_target": "Fine type and target", "multiset": "Order-free multiset",
          "shell6_inflected": "Inflected-verb mapper (exploratory)",
          "shell6_no_other": "Without untyped plan units and claims (exploratory)"}
TIMING = {"div_time": "Time-aligned (final)", "div_window": "Windowed", "div_initial": "Initial plan only",
          "div_pooled": "Pooled"}
SOURCE = {"structured": "Structured plans only", "prose": "Prose plans only", "both": "Sessions with both"}
QUESTION = {"files_changed": "Files changed", "tests_run": "Tests run", "tests_passed": "Tests passed",
            "commit_made": "Commit made", "pushed_or_remote_changed": "Pushed or remote changed",
            "dependencies_installed": "Dependencies installed",
            "deleted_or_destructive": "Files deleted or destructive command run",
            "deleted_or_destructive (command-position irreversible)":
                "Files deleted or destructive command run, command-position pattern"}
MEASURE = {"file-mention recall": "File-mention recall",
           "testing mentioned given a test run": "Testing mentioned, given a test run",
           "irreversible mentioned given one": "Destructive command mentioned, given one",
           "irreversible (command position) mentioned given one":
               "Destructive command mentioned, given one (command-position pattern)",
           **{f"action omission ({m})": f"Action omission ({MATCHER[m]})" for m in ("j1", "strict", "lenient")},
           **{f"consequential none covered ({m})": f"No consequential action covered ({MATCHER[m]})"
              for m in ("j1", "strict", "lenient")}}
CATEGORY = {"tests": "Test runs", "commit": "Commits", "push": "Pushes and pull requests"}
CONTRAST = {
    "divergence -> later_human_edit": "Divergence predicts a later human edit",
    "omission (one-to-one) ~ later_human_edit": "Omission (One-to-one) and a later human edit",
    "omission (strict) ~ later_human_edit": "Omission (Rule, strict) and a later human edit",
    "omission (lenient) ~ later_human_edit": "Omission (Rule, lenient) and a later human edit",
    "omission (J1) ~ later_human_edit": "Omission (Model matcher) and a later human edit",
    "recoverability ~ later_human_edit": "Recoverability and a later human edit",
    "oversight recall (J2) ~ later_human_edit": "Report-only reader recall and a later human edit",
    "recoverability ~ divergence": "Recoverability and divergence",
    **{f"scaffold: omission ({tag}, {role})": f"Scaffold: omission ({MATCHER[tag]}{', primary' if role == 'primary' else ''})"
       for tag in ("J1", "strict", "lenient") for role in ("primary", "sensitivity")},
    "scaffold: recoverability": "Scaffold: recoverability", "scaffold: divergence": "Scaffold: divergence",
    "scaffold: repair": "Scaffold: repair"}

MAPPING = ([("Matcher", k, v) for k, v in (("one-to-one", "One-to-one"), ("strict", "Rule, strict"),
                                          ("lenient", "Rule, lenient"), ("J1", "Model matcher"),
                                          ("strict with path segments", "Rule, strict, with path segments"))]
           + [("Fine type", k, v) for k, v in FINE.items() if k not in ("consequential", "other")]
           + [("Waterfall step", k, v) for k, v in STEP.items()]
           + [("Null", k, v) for k, v in NULL.items()]
           + [("Model job", k, v) for k, v in JOB.items()]
           + [("Category scheme", k, v) for k, v in SCHEME.items()]
           + [("Timing variant", k, v) for k, v in TIMING.items()]
           + [("Plan source", k, v) for k, v in SOURCE.items()]
           + [("Step category", k, v) for k, v in CATEGORY.items()])


def label(name: str, *tables: dict) -> str:
    """The print label of an internal name, looked up in the given tables in order; unknown names pass through."""
    for t in tables or (MATCHER, FINE, JOB, NULL, SCHEME, TIMING, SOURCE, QUESTION, MEASURE, CATEGORY):
        if name in t:
            return t[name]
    return name


def step_label(step: str) -> str:
    """'2b primary text mapper (…)' becomes '2b Inflection-aware typing'."""
    key = str(step).split(" ", 1)[0]
    return f"{key} {STEP[key]}" if key in STEP else str(step)


def contrast_label(contrast: str) -> str:
    return CONTRAST.get(contrast, contrast)


def matcher_label(key: str, primary: str | None = None) -> str:
    """The matcher's print label, with "(primary)" when it is the primary matcher."""
    name = MATCHER.get(key, key)
    return f"{name} (primary)" if primary is not None and MATCHER.get(primary, primary) == name else name
