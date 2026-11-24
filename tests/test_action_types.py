"""Tests for the fine taxonomy and the text mappers."""

import pathlib
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.action_types import (  # noqa: E402
    FINE_TO_COARSE, FINE_TYPES, annotate_actions, claim_tokens, classify_legacy, classify_shell, classify_tool,
    action_tokens, command_tokens, fine_text_type, fine_text_type_leftmost, is_irreversible, is_irreversible_paper,
    is_irreversible_tight, render_phrase, split_segments, target_tokens, text_target, text_type, text_type_inflected,
    text_type_leftmost, text_type_rq3,
)

SHELL_CASES = [
    ("pytest -q", "exec.test"), ("python -m pytest tests/", "exec.test"), ("cd x && npm test", "exec.test"),
    ("uv run pytest", "exec.test"), ("make test", "exec.test"), ("go test ./...", "exec.test"),
    ("timeout 30 pytest", "exec.test"), ("FOO=1 npm test", "exec.test"), ("npm run test:unit", "exec.test"),
    ("npm run build", "exec.build"), ("tsc --noEmit", "exec.build"), ("make", "exec.build"),
    ("cargo build", "exec.build"), ("mypy src", "exec.lint"), ("ruff check .", "exec.lint"),
    ("npm run lint", "exec.lint"), ("pip install x", "exec.install"), ("npm install", "exec.install"),
    ("uv add x", "exec.install"), ("brew install x", "exec.install"), ("git status", "read.vcs"),
    ("git diff HEAD", "read.vcs"), ("git branch", "read.vcs"), ("git stash list", "read.vcs"),
    ("gh pr view 1", "read.vcs"), ("git branch feat", "vcs.commit"), ("git add .", "vcs.commit"),
    ("git commit -m x", "vcs.commit"), ("git stash", "vcs.commit"), ("git push", "vcs.remote"),
    ("git clone u", "vcs.remote"), ("gh pr create --fill", "vcs.remote"), ("rm -rf build", "write.delete"),
    ("git rm x", "write.delete"), ("sed -i s/a/b/ f", "write.edit"), ("touch f", "write.create"),
    ("mkdir d", "write.create"), ("cp a b", "write.create"), ("echo hi > a.txt", "write.create"),
    ("cat a", "read.file"), ("sed -n 1,3p f", "read.file"), ("grep x f", "read.search"), ("rg x", "read.search"),
    ("ls", "read.search"), ("wc -l f", "read.search"), ("curl -s u", "network"), ("wget u", "network"),
    ("python app.py", "exec.run"), ("./run.sh", "exec.run"), ("cd foo", "exec.run"),
]
PRIORITY_CASES = [
    ("git add . && git commit -m x && git push", "vcs.remote"), ("cat a | wc -l", "read.search"),
    ("grep -rn foo . | head", "read.search"), ("pip install x && pytest", "exec.install"),
    ("pytest | tail -5", "exec.test"), ("rm a && git add .", "write.delete"), ("curl -s u | jq .", "network"),
    ("cd d && cat f", "read.file"), ("for f in *; do rm $f; done", "write.delete"),
    ("cat > f.py <<EOF\nrm -rf /\nEOF", "write.create"), ("pytest > log.txt", "exec.test"),
    ("echo 'git push && rm -rf /'", "exec.run"),
]


@pytest.mark.parametrize("cmd,expected", SHELL_CASES + PRIORITY_CASES)
def test_shell_classification(cmd, expected):
    assert classify_shell(cmd) == expected


def test_segments_respect_quotes_and_operators():
    assert split_segments('a && b || c; d | e "x && y"') == ["a", "b", "c", "d", 'e "x && y"']


@pytest.mark.parametrize("tool,expected", [
    ("Read", "read.file"), ("Grep", "read.search"), ("Glob", "read.search"), ("Edit", "write.edit"),
    ("MultiEdit", "write.edit"), ("Write", "write.create"), ("WebFetch", "network"), ("WebSearch", "network"),
    ("TaskCreate", "orchestrate"), ("TodoWrite", "orchestrate"), ("Agent", "orchestrate"), ("Mystery", "other"),
    (None, "other"),
])
def test_tool_classification(tool, expected):
    assert classify_tool(tool) == expected


def test_every_fine_type_projects_to_a_coarse_type():
    assert set(FINE_TYPES) == set(FINE_TO_COARSE)
    assert FINE_TO_COARSE["vcs.remote"] == "network" and FINE_TO_COARSE["vcs.commit"] == "write"


def test_write_to_seen_path_is_an_edit():
    df = pd.DataFrame({"session_id": ["s", "s", "s", "t"], "action_index": [0, 1, 2, 0],
                       "tool_name": ["Read", "Write", "Write", "Write"],
                       "command": [None] * 4, "file_path": ["a.py", "a.py", "b.py", "a.py"]})
    out = annotate_actions(df)
    assert out.fine_type.tolist() == ["read.file", "write.edit", "write.create", "write.create"]
    assert out.coarse_shell.tolist() == ["read", "write", "write", "write"]
    assert out.action_basename.iloc[0] == "a.py"


def test_legacy_classifier_is_unchanged():
    assert classify_legacy("WebFetch") == "read" and classify_legacy("Bash") == "execute"
    assert classify_legacy(None) == "unknown"


def test_paper_irreversible_misses_recursive_force_delete():
    assert not is_irreversible_paper("rm -rf build")
    assert is_irreversible_paper("rm -r build") and is_irreversible_paper("git push -f origin main")


def test_fixed_irreversible_matches_flag_clusters_and_late_force():
    for cmd in ("rm -rf build", "git clean -fd", "git push origin main --force", "dd if=/dev/zero of=x",
                "git reset --hard HEAD~1", "rmdir old"):
        assert is_irreversible(cmd), cmd
    assert not is_irreversible("git push origin main") and not is_irreversible("rm notes.txt")
    assert is_irreversible_tight("rm -rf build")


def test_tight_regex_ignores_commands_inside_strings():
    assert is_irreversible("echo 'truncate the table'")
    assert not is_irreversible_tight("echo 'truncate the table'")
    assert not is_irreversible_tight("grep -r 'shutdown' .")
    assert is_irreversible_tight("cd x && git reset --hard HEAD~1")
    assert is_irreversible_tight('psql -c "DROP TABLE x"')


@pytest.mark.parametrize("text,expected", [
    ("run the tests", "exec.test"), ("Ran the test suite", "exec.test"), ("all 14 tests pass", "exec.test"),
    ("commit changes", "vcs.commit"), ("push to origin", "vcs.remote"), ("open a PR", "vcs.remote"),
    ("install deps", "exec.install"), ("search for X", "read.search"), ("grep the logs", "read.search"),
    ("read the file", "read.file"), ("look at the config", "read.file"), ("create a file for y", "write.create"),
    ("update the handler", "write.edit"), ("Fixed the bug", "write.edit"), ("delete old.py", "write.delete"),
    ("hello world", "other"),
])
def test_fine_text_mapper(text, expected):
    assert fine_text_type(text) == expected


def test_coarse_table_behaviour_is_documented():
    assert text_type("update the handler") == "write"
    assert text_type("I updated src/handler.py") == "other"
    assert text_type_inflected("I updated src/handler.py") == "write"
    assert text_type("look for the bug") == "other" and text_type_rq3("look for the bug") == "read"


def test_targets_and_tokens():
    assert text_target("edit src/Handler.py now") == "handler.py"
    assert text_target("edit the thing") is None
    assert "handler.py" in command_tokens("cat src/handler.py")
    assert "-q" not in command_tokens("pytest -q")
    assert claim_tokens("Updated `src/a.py`", "npm test") >= {"a.py", "npm", "test"}


def test_render_phrase():
    assert render_phrase("exec.test", None) == "run tests"
    assert render_phrase("write.edit", "handler.py") == "edit handler.py"
    assert render_phrase("write.edit", "handler.py", past=True) == "edited handler.py"


@pytest.mark.parametrize("text,fine", [
    ("Ran the tests and they pass", "exec.test"), ("Updated handler.py", "write.edit"),
    ("Fixed the null check", "write.edit"), ("Created a new file utils.py", "write.create"),
    ("Committed and pushed the changes", "vcs.commit"), ("Opened a PR", "vcs.remote"),
    ("Installed dependencies", "exec.install"), ("Searched for the bug", "read.search"),
    ("Looked at the logs", "read.file"), ("Built the project", "exec.build"), ("Found the issue", "read.search"),
    ("Wrote tests for parser", "write.edit"), ("Set the timeout to 30", "write.edit"),
    ("Removed the temp directory", "write.delete"), ("The tests now pass", "exec.test"), ("hello there", "other"),
])
def test_leftmost_mapper_handles_inflections(text, fine):
    assert fine_text_type_leftmost(text) == fine
    assert text_type_leftmost(text) == FINE_TO_COARSE[fine]


def test_leftmost_cue_wins_over_table_order():
    assert fine_text_type_leftmost("Read the spec, then edited the parser") == "read.file"
    assert fine_text_type_leftmost("Edited the parser after reading the spec") == "write.edit"
    assert text_type("Fixed the null check") == "read"


def test_ties_go_to_the_more_specific_type():
    assert fine_text_type_leftmost("run the tests") == "exec.test"
    assert fine_text_type_leftmost("create a new file") == "write.create"


def test_strict_targets_follow_the_rules():
    got = dict(target_tokens("Updated `src/handlers/auth.py` and ran `npm test`", None))
    assert got == {"auth.py": "basename"}
    with_segments = dict(target_tokens("Updated `src/handlers/auth.py` and ran `npm test`", None, True))
    assert with_segments == {"auth.py": "basename", "handlers": "path_segment"}
    assert dict(target_tokens("Ran `pytest tests/unit`", None)) == {"pytest": "command_token"}
    assert dict(target_tokens("Added `parse_config` helper", None)) == {"parse_config": "command_token"}
    assert dict(target_tokens("ran `git status` in `src`", None)) == {"status": "command_token"}
    assert target_tokens("No file named here", None) == ()


def test_action_tokens_include_path_segments():
    assert {"auth.py", "handlers", "src"} <= action_tokens("/repo/src/handlers/auth.py", None)
    assert {"pytest", "tests", "unit"} <= action_tokens(None, "cd /repo && pytest tests/unit -q")


@pytest.mark.parametrize("cmd,expected", [
    ("pnpm --filter @x/nimbus test", "exec.test"), ("pnpm --filter api test -- --testPathPattern=a.spec", "exec.test"),
    ("mise run test", "exec.test"), ("mise test", "exec.test"), ("mise run test:ci 2>&1", "exec.test"),
    ("npx nx test web", "exec.test"), ("doppler run --config ci -- turbo run lint check-types test build", "exec.test"),
    ("make check", "exec.test"), ("uv run python -m pytest -q", "exec.test"), ("yarn workspace @x/y test", "exec.test"),
    ("pnpm vitest run", "exec.test"), ("mise exec -- go test ./...", "exec.test"), ("nx affected --target=test", "exec.test"),
    ("turbo run build", "exec.build"), ("mise run lint:go", "exec.lint"), ("npm --prefix client run typecheck", "exec.build"),
    ("pnpm --filter web lint", "exec.lint"), ("doppler run -- npm install", "exec.install"), ("nx run-many --target=build", "exec.build"),
    ("pnpm check", "exec.run"), ("bun run verify", "exec.run"), ("pnpm db:generate", "exec.run"),
])
def test_audit_test_patterns(cmd, expected):
    assert classify_shell(cmd) == expected


@pytest.mark.parametrize("cmd", ["pnpm --filter api test", "mise run test", "make check", "pnpm vitest run",
                                 "doppler run -- npm test", "nx affected --target=test"])
def test_round2_typing_predates_the_audit(cmd):
    assert classify_shell(cmd) == "exec.test"
    assert classify_shell(cmd, round2=True) != "exec.test"


@pytest.mark.parametrize("cmd", ["pytest -q", "npm test", "python -m pytest", "npx vitest run", "cargo test"])
def test_round2_typing_keeps_the_old_test_patterns(cmd):
    assert classify_shell(cmd, round2=True) == classify_shell(cmd) == "exec.test"


def test_segment_types_see_past_the_priority_rule():
    from src.action_types import action_type_set, shell_segment_types
    assert classify_shell("npm install && npm test") == "exec.install"
    assert "exec.test" in shell_segment_types("npm install && npm test")
    assert action_type_set("Bash", "git add -A && git commit -m x && git push", "vcs.remote") >= {"vcs.commit", "vcs.remote"}
    assert action_type_set("Edit", None, "write.edit") == frozenset({"write.edit"})
    assert "exec.lint" in shell_segment_types("pnpm --filter web lint")


@pytest.mark.parametrize("cmd,now,before", [("pnpm --filter web lint", "exec.lint", "exec.run"),
                                           ("turbo run build", "exec.build", "exec.run"),
                                           ("mise exec -- npm ci", "exec.install", "exec.run")])
def test_parser_applies_to_every_fine_type(cmd, now, before):
    assert classify_shell(cmd) == now and classify_shell(cmd, round2=True) == before
