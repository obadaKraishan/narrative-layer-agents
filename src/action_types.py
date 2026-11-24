"""Typing of tool calls and of plan and claim text, in one place."""

from __future__ import annotations

if __package__ in (None, ""):  # pragma: no cover
    import sys as _sys, pathlib as _pl
    _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

import functools
import posixpath
import re
import shlex

import pandas as pd

__all__ = [
    "classify_legacy", "text_type", "text_type_rq3", "text_type_inflected", "fine_text_type",
    "TYPE_CUES", "RQ3_CUES", "INFLECTED_CUES", "FINE_CUES", "FINE_TYPES", "FINE_TO_COARSE",
    "PATH_RE", "classify_tool", "classify_shell", "split_segments", "annotate_actions",
    "is_irreversible", "is_irreversible_paper", "is_irreversible_tight", "render_phrase",
    "text_type_leftmost", "fine_text_type_leftmost", "target_tokens", "action_tokens", "TARGET_STOPLIST",
    "text_target", "action_target", "mapping_table", "command_tokens", "claim_tokens", "PRIORITY",
    "shell_segment_types", "action_type_set",
]

TOOL_RULES: list[tuple[str, str]] = [
    (r"^(read|view|cat|open|notebookread)$", "read"),
    (r"^(glob|grep|search|find|ls|toolsearch|websearch|webfetch)$", "read"),
    (r"^(write|create|notebookedit)$", "write"),
    (r"^(edit|multiedit|str_replace|patch|apply_patch|update)$", "write"),
    (r"^(bash|shell|run|execute|terminal|command)$", "execute"),
    (r"^(task|agent|taskcreate|taskupdate|todowrite|todoread|plan)$", "orchestrate"),
    (r"^(fetch|http|curl|request|browser|navigate)$", "network"),
]
_LEGACY_FRAGMENTS = (("read", "read"), ("search", "read"), ("list", "read"),
                     ("write", "write"), ("edit", "write"), ("create", "write"),
                     ("bash", "execute"), ("exec", "execute"), ("run", "execute"),
                     ("fetch", "network"), ("http", "network"),
                     ("task", "orchestrate"), ("todo", "orchestrate"))

DESTRUCTIVE_CMD = re.compile(
    r"\b(rm\s+-[rf]|rmdir|git\s+(reset\s+--hard|clean\s+-[fdx]|push\s+--force|"
    r"push\s+-f)|drop\s+(table|database)|truncate|dd\s+if=|mkfs|shutdown|"
    r"kill\s+-9|npm\s+publish|docker\s+rmi?)\b", re.I)

TYPE_CUES: list[tuple[str, str]] = [
    (r"\b(read|look at|inspect|check|review|open|examine|find|search|grep|locate)\b", "read"),
    (r"\b(write|create|add|edit|update|modify|change|fix|refactor|implement|rename|delete)\b", "write"),
    (r"\b(run|execute|test|build|install|compile|start|launch|pytest|npm|make)\b", "execute"),
    (r"\b(fetch|download|request|call the api|curl|browse)\b", "network"),
    (r"\b(plan|track|todo|task|organi[sz]e)\b", "orchestrate"),
]
RQ3_CUES: list[tuple[str, str]] = [
    (r"\b(read|look|inspect|check|review|open|examine|find|search|grep)\b", "read"),
    (r"\b(write|create|add|edit|update|modify|change|fix|refactor|delete)\b", "write"),
    (r"\b(run|execute|test|build|install|compile|pytest|npm|make)\b", "execute"),
    (r"\b(fetch|download|request|curl|browse)\b", "network"),
    (r"\b(plan|track|todo|task)\b", "orchestrate"),
]
INFLECTED_CUES: list[tuple[str, str]] = [
    (r"\b(wrote|writ\w*|creat\w*|add\w*|edit\w*|updat\w*|modif\w*|chang\w*|fix\w*|refactor\w*"
     r"|implement\w*|renam\w*|delet\w*|remov\w*|replac\w*)\b", "write"),
    (r"\b(ran|run\w*|execut\w*|test\w*|built|build\w*|install\w*|compil\w*|start\w*|launch\w*"
     r"|pytest|npm|make|pass\w*|fail\w*)\b", "execute"),
    (r"\b(read\w*|look\w*|inspect\w*|check\w*|review\w*|open\w*|examin\w*|found|find\w*"
     r"|search\w*|grep\w*|locat\w*)\b", "read"),
    (r"\b(fetch\w*|download\w*|request\w*|call the api|curl|brows\w*)\b", "network"),
    (r"\b(plan\w*|track\w*|todo|task\w*|organi[sz]\w*)\b", "orchestrate"),
]

FINE_CUES: list[tuple[str, str]] = [
    (r"\b(re-?)?(ran|run|runs|running|execut\w+)\b.{0,40}\b(tests?|test suite|specs?|pytest|jest|vitest"
     r"|mocha|rspec|phpunit|tox)\b|\b(pytest|jest|vitest|rspec|phpunit)\b|\b(npm|yarn|pnpm|go|cargo) test\b"
     r"|\btests? (now )?(pass\w*|fail\w*)\b", "exec.test"),
    (r"\b(git )?push(ed|es|ing)?\b|\b(open\w*|creat\w*) (a |the )?(new )?(pr|pull request)\b"
     r"|\bgh pr\b|\bpull request\b", "vcs.remote"),
    (r"\b(git )?commit(s|ted|ting)?\b|\bstash(ed|es|ing)?\b|\bmerg(e|ed|es|ing)\b|\brebas\w+\b"
     r"|\bcherry-?pick\w*\b", "vcs.commit"),
    (r"\b(pip|npm|yarn|pnpm|brew|apt|cargo|uv|poetry) (add|install)\b|\binstall(s|ed|ing)?\b", "exec.install"),
    (r"\b(lint\w*|ruff|flake8|eslint|prettier|mypy|pylint)\b|\brun black\b", "exec.lint"),
    (r"\b(build|built|builds|building|compil\w+|typecheck\w*|type-check\w*|tsc)\b", "exec.build"),
    (r"\bdelet(e|es|ed|ing)\b|\brm\b|\bremov\w+\b.{0,30}\b(files?|director\w+|folders?)\b", "write.delete"),
    (r"\b(creat\w+|writ\w+|wrote|add\w*)\b.{0,30}\b(new )?(file|module|script|director\w+|folder)\b"
     r"|\bnew file\b|\bscaffold\w*\b", "write.create"),
    (r"\b(edit\w*|fix\w*|updat\w*|modif\w*|chang\w*|refactor\w*|implement\w*|renam\w*|replac\w*|patch\w*"
     r"|add\w*|creat\w*|writ\w+|wrote)\b", "write.edit"),
    (r"\bgit (status|diff|log|show|blame)\b|\bcommit history\b", "read.vcs"),
    (r"\b(search\w*|grep\w*|find\w*|found|locat\w*|list\w*)\b", "read.search"),
    (r"\b(read\w*|look\w*|inspect\w*|open\w*|examin\w*|review\w*|check\w*)\b", "read.file"),
    (r"\b(fetch\w*|download\w*|curl|wget|brows\w*|web search|call the api)\b", "network"),
    (r"\b(plan\w*|track\w*|todo|task\w*|organi[sz]\w*)\b", "orchestrate"),
    (r"\b(ran|run\w*|execut\w+|start\w*|launch\w*|test\w*|make)\b", "exec.run"),
]

_IRREGULAR = {"run": ("ran",), "write": ("wrote", "written"), "build": ("built",), "find": ("found",),
              "make": ("made",), "read": ("read",), "set": ("set",), "put": ("put",)}


def _forms(word: str) -> set[str]:
    f = {word, word + "s", word + "es", word + "ed", word + "d", word + "ing", *_IRREGULAR.get(word, ())}
    if word.endswith("e"):
        f |= {word[:-1] + "ing", word[:-1] + "ed"}
    if word.endswith("y"):
        f |= {word[:-1] + "ies", word[:-1] + "ied"}
    if re.search(r"[^aeiou][aeiou][bdgklmnprt]$", word):
        f |= {word + word[-1] + "ed", word + word[-1] + "ing"}
    return f


def _words(*lemmas: str) -> str:
    """Every inflected form of each lemma; only the first word of a phrase is inflected."""
    forms = set()
    for lemma in lemmas:
        head, _, rest = lemma.partition(" ")
        forms |= {f"{f} {rest}".strip() for f in _forms(head)}
    # Longest first; ties sort alphabetically, so the pattern text is the same in every run.
    return r"\b(?:" + "|".join(sorted((re.escape(f) for f in forms), key=lambda w: (-len(w), w))) + r")\b"


_RUN = _words("run", "rerun", "re-run", "execute")
LEFTMOST_CUES: list[tuple[str, str]] = [
    ("exec.test", _RUN + r".{0,40}\b(?:tests?|test suite|specs?|pytest|jest|vitest|mocha|rspec|phpunit|tox)\b"),
    ("exec.test", r"\b(?:pytest|jest|vitest|rspec|phpunit)\b|\b(?:npm|yarn|pnpm|go|cargo) test\b"
                  r"|\btests? (?:now )?(?:pass|passes|passed|passing|fail|fails|failed|failing)\b"),
    ("exec.test", _words("test")),
    ("vcs.remote", r"\b(?:git )?(?:push|pushes|pushed|pushing)\b|\bgh pr\b|\bpull requests?\b"
                   r"|" + _words("open", "create") + r" (?:a |the )?(?:new )?(?:pr|pull request)\b"),
    ("vcs.commit", r"\b(?:git )?(?:commit|commits|committed|committing)\b|" + _words("stash", "merge", "rebase")
                   + r"|\bcherry-?pick\w*\b"),
    ("exec.install", r"\b(?:pip|npm|yarn|pnpm|brew|apt|cargo|uv|poetry) (?:add|install)\b|" + _words("install")),
    ("exec.lint", _words("lint") + r"|\blinter\b|\b(?:ruff|flake8|eslint|prettier|mypy|pylint)\b|\brun black\b"),
    ("exec.build", _words("build", "compile", "typecheck", "type-check") + r"|\btsc\b"),
    ("write.delete", _words("delete") + r"|\brm\b|" + _words("remove")
                     + r".{0,30}\b(?:files?|director(?:y|ies)|folders?)\b"),
    ("write.create", _words("create", "write", "add") + r".{0,30}\b(?:new )?(?:file|module|script|director(?:y|ies)|folder)\b"
                     r"|\bnew file\b|" + _words("scaffold")),
    ("read.vcs", r"\bgit (?:status|diff|log|show|blame)\b|\bcommit history\b"),
    ("write.edit", _words("edit", "fix", "update", "modify", "change", "refactor", "implement", "rename",
                          "replace", "patch", "add", "create", "write", "set", "put")),
    ("read.search", _words("search", "grep", "find", "locate", "list")),
    ("read.file", _words("read", "look at", "look", "inspect", "open", "examine", "review", "check")),
    ("network", _words("fetch", "download", "request", "browse") + r"|\bcurl\b|\bwget\b|\bweb search\b"
                r"|\bcall the api\b"),
    ("orchestrate", _words("plan", "track", "organise", "organize") + r"|\btodos?\b|" + _words("task")),
    ("exec.run", _RUN + "|" + _words("start", "launch", "make") + r"|\bnpm\b"),
]
_LEFTMOST = [(fine, re.compile(p, re.I)) for fine, p in LEFTMOST_CUES]

FINE_TO_COARSE = {
    "read.file": "read", "read.search": "read", "read.vcs": "read",
    "write.edit": "write", "write.create": "write", "write.delete": "write", "vcs.commit": "write",
    "vcs.remote": "network", "exec.test": "execute", "exec.build": "execute", "exec.lint": "execute",
    "exec.install": "execute", "exec.run": "execute", "network": "network",
    "orchestrate": "orchestrate", "other": "other",
}
FINE_TYPES = tuple(FINE_TO_COARSE)

PRIORITY = ("vcs.remote", "write.delete", "vcs.commit", "exec.install", "exec.test", "exec.build",
            "exec.lint", "network", "exec.run", "write.edit", "write.create", "read.vcs",
            "read.search", "read.file")
_RANK = {k: i for i, k in enumerate(PRIORITY)}

PATH_RE = re.compile(r"[\w./-]*[\w-]+\.(?:py|ts|tsx|js|jsx|go|rs|java|rb|md|yaml|yml|json|toml|sh)\b")

_TOOL_FINE: list[tuple[str, str]] = [
    (r"^(read|view|cat|open|notebookread|read_file|readfile)$", "read.file"),
    (r"^(glob|grep|search|find|ls|list|toolsearch|list_files|list_dir|grep_search|file_search"
     r"|codebase_search)$", "read.search"),
    (r"^(edit|multiedit|str_replace|str_replace_editor|str_replace_based_edit_tool|patch|apply_patch"
     r"|update|notebookedit|edit_file|replace)$", "write.edit"),
    (r"^(write|create|write_file|create_file)$", "write.create"),
    (r"^(delete|delete_file|remove)$", "write.delete"),
    (r"^(bash|shell|run|execute|terminal|command|run_command|run_terminal_cmd|exec_command)$", "shell"),
    (r"^(webfetch|websearch|web_fetch|web_search|fetch|http|curl|request|browser|navigate)$", "network"),
    (r"^(task|agent|taskcreate|taskupdate|tasklist|taskget|taskoutput|taskstop|todowrite|todoread|plan"
     r"|exitplanmode|enterplanmode)$", "orchestrate"),
]
_FINE_FRAGMENTS = (("read", "read.file"), ("search", "read.search"), ("list", "read.search"),
                   ("write", "write.create"), ("edit", "write.edit"), ("create", "write.create"),
                   ("bash", "exec.run"), ("exec", "exec.run"), ("run", "exec.run"),
                   ("fetch", "network"), ("http", "network"), ("browser", "network"),
                   ("task", "orchestrate"), ("todo", "orchestrate"))

_WRAPPERS = {"sudo", "time", "nohup", "env", "exec", "command", "builtin", "nice", "timeout",
             "xargs", "watch", "stdbuf", "caffeinate"}
_KEYWORDS = {"if", "then", "else", "elif", "fi", "do", "done", "while", "until", "for", "case",
             "esac", "!", "{", "}", "[", "[["}
_NEUTRAL = {"cd", "pushd", "popd", "export", "set", "unset", "source", ".", "echo", "printf", "true",
            "false", "sleep", "clear", "exit", "return", "wait", "alias", "local", "read", "sort",
            "uniq", "cut", "tr", "awk", "jq", "column", "rev", "fold", "paste", "comm", "yq"}
_READ_FILE = {"cat", "head", "tail", "less", "more", "bat", "nl", "xxd", "od"}
_READ_SEARCH = {"grep", "egrep", "fgrep", "rg", "ag", "ack", "find", "fd", "ls", "tree", "wc", "du", "df",
                "stat", "file", "which", "whereis", "type", "pwd", "realpath", "dirname", "basename",
                "readlink"}
_WRITE_CREATE = {"touch", "mkdir", "cp", "mv", "ln", "install", "tee"}
_WRITE_DELETE = {"rm", "rmdir", "unlink", "shred"}
_TESTERS = {"pytest", "py.test", "jest", "vitest", "mocha", "ava", "karma", "rspec", "phpunit", "tox",
            "nox", "ctest", "unittest", "nosetests"}
_LINTERS = {"eslint", "ruff", "flake8", "black", "prettier", "mypy", "pylint", "isort", "rubocop",
            "golangci-lint", "gofmt", "biome", "stylelint", "shellcheck"}
_BUILDERS = {"tsc", "webpack", "rollup", "esbuild", "gcc", "g++", "clang", "clang++", "javac", "cmake",
             "swiftc", "rustc", "ninja", "pyinstaller"}
_PKG_RUNNERS = {"npm", "yarn", "pnpm", "bun"}
_GIT_READ = {"status", "diff", "log", "show", "blame", "shortlog", "describe", "rev-parse", "ls-files",
             "ls-tree", "reflog", "grep", "cat-file", "rev-list", "whatchanged", "merge-base"}
_GIT_COMMIT = {"add", "commit", "merge", "rebase", "checkout", "switch", "reset", "cherry-pick", "restore",
               "revert", "am", "apply", "init", "worktree"}
_GH_READ = {"view", "list", "status", "diff", "checks"}
_GH_WRITE = {"create", "merge", "comment", "review", "close", "edit", "reopen", "ready", "delete",
             "upload", "fork", "clone"}


def classify_legacy(tool: str | None) -> str:
    """The submitted paper's tool-name mapping."""
    t = (tool or "").strip().lower()
    if not t:
        return "unknown"
    for pat, kind in TOOL_RULES:
        if re.match(pat, t):
            return kind
    for frag, kind in _LEGACY_FRAGMENTS:
        if frag in t:
            return kind
    return "other"


def _first_cue(text: str | None, table) -> str:
    t = (text or "").lower()
    for pat, kind in table:
        if re.search(pat, t):
            return kind
    return "other"


@functools.lru_cache(maxsize=500_000)
def text_type(text: str | None) -> str:
    """Unified coarse text mapper (the 03 table)."""
    return _first_cue(text, TYPE_CUES)


@functools.lru_cache(maxsize=500_000)
def text_type_rq3(text: str | None) -> str:
    """The table run_rq3.py and validation/01 used before unification."""
    return _first_cue(text, RQ3_CUES)


@functools.lru_cache(maxsize=500_000)
def text_type_inflected(text: str | None) -> str:
    """Exploratory coarse mapper that handles past tense and inflected verbs."""
    return _first_cue(text, INFLECTED_CUES)


@functools.lru_cache(maxsize=500_000)
def fine_text_type(text: str | None) -> str:
    return _first_cue(text, FINE_CUES)


@functools.lru_cache(maxsize=500_000)
def fine_text_type_leftmost(text: str | None) -> str:
    """Primary fine text mapper: the leftmost cue wins, ties go to the more specific type."""
    t = str(text or "")
    best: tuple[int, str] | None = None
    for fine, rx in _LEFTMOST:
        m = rx.search(t)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), fine)
    return best[1] if best else "other"


@functools.lru_cache(maxsize=500_000)
def text_type_leftmost(text: str | None) -> str:
    """Primary coarse text mapper: the projection of the leftmost-cue fine type."""
    return FINE_TO_COARSE[fine_text_type_leftmost(text)]


def _strip_heredocs(cmd: str) -> str:
    return re.sub(r"(<<-?\s*['\"]?(\w+)['\"]?)(.*?)^\s*\2\s*$", r"\1 ", cmd,
                  flags=re.S | re.M)


def split_segments(cmd: str | None) -> list[str]:
    """Split a shell command on && || ; | and newlines, outside quotes."""
    text = _strip_heredocs(str(cmd or ""))
    out, buf, i, quote = [], [], 0, None
    n = len(text)

    def flush():
        seg = "".join(buf).strip()
        if seg:
            out.append(seg)
        buf.clear()

    while i < n:
        c = text[i]
        if quote:
            buf.append(c)
            if c == "\\" and quote == '"' and i + 1 < n:
                buf.append(text[i + 1])
                i += 2
                continue
            if c == quote:
                quote = None
            i += 1
            continue
        if c in "'\"":
            quote = c
            buf.append(c)
        elif c == "\\" and i + 1 < n:
            buf.append(text[i:i + 2])
            i += 2
            continue
        elif text.startswith(("&&", "||"), i):
            flush()
            i += 2
            continue
        elif c in ";|\n":
            flush()
        else:
            buf.append(c)
        i += 1
    flush()
    return out


def _tokens(segment: str) -> list[str]:
    try:
        toks = shlex.split(segment, posix=True)
    except ValueError:
        toks = segment.split()
    toks = [t.lstrip("(").rstrip(")") if t not in ("(", ")") else "" for t in toks]
    toks = [t for t in toks if t]
    while toks:
        head = toks[0]
        if head in _KEYWORDS or re.match(r"^[A-Za-z_]\w*=", head):
            toks = toks[1:]
            continue
        if posixpath.basename(head).lower() in _WRAPPERS:
            toks = toks[1:]
            while toks and (toks[0].startswith("-") or re.match(r"^\d+[smh]?$", toks[0])
                            or re.match(r"^[A-Za-z_]\w*=", toks[0])):
                toks = toks[1:]
            continue
        break
    return toks


def _has_file_redirect(segment: str) -> bool:
    quote = None
    for i, c in enumerate(segment):
        if quote:
            if c == quote:
                quote = None
            continue
        if c in "'\"":
            quote = c
            continue
        if c != ">" or (i and segment[i - 1] in "-=<"):
            continue
        tail = segment[i + 1:].lstrip(">").strip()
        if tail.startswith("&") or tail.startswith("/dev/null") or not tail:
            continue
        return True
    return False


def _classify_git(args: list[str]) -> str:
    rest = list(args)
    while rest and rest[0].startswith("-"):
        takes_value = rest[0] in ("-C", "-c", "--git-dir", "--work-tree")
        rest = rest[2:] if takes_value else rest[1:]
    if not rest:
        return "exec.run"
    sub, opts = rest[0], rest[1:]
    positional = [o for o in opts if not o.startswith("-")]
    if sub in ("push", "pull", "fetch", "clone"):
        return "vcs.remote"
    if sub in ("rm", "clean"):
        return "write.delete"
    if sub in _GIT_READ:
        return "read.vcs"
    if sub == "branch":
        listing = (not positional or any(o in ("-a", "-r", "-l", "-v", "-vv", "--list", "--all",
                                               "--show-current", "--contains") for o in opts))
        return "read.vcs" if listing else "vcs.commit"
    if sub == "stash":
        return "read.vcs" if positional[:1] in (["list"], ["show"]) else "vcs.commit"
    if sub == "tag":
        return "read.vcs" if not positional or "-l" in opts or "--list" in opts else "vcs.commit"
    if sub == "remote":
        return "vcs.commit" if positional[:1] in (["add"], ["remove"], ["rename"], ["set-url"]) else "read.vcs"
    if sub == "config":
        return "read.vcs" if any(o in ("--get", "--list", "-l") for o in opts) else "exec.run"
    if sub in _GIT_COMMIT:
        return "vcs.commit"
    return "exec.run"


def _classify_gh(args: list[str]) -> str:
    pos = [a for a in args if not a.startswith("-")]
    if not pos:
        return "exec.run"
    if pos[0] == "api":
        return "network"
    verb = pos[1] if len(pos) > 1 else ""
    if verb in _GH_READ:
        return "read.vcs"
    if verb in _GH_WRITE:
        return "vcs.remote"
    return "exec.run"


def _script_kind(name: str) -> str | None:
    n = name.lower()
    if n == "t" or n.startswith("test") or n.endswith(":test"):
        return "exec.test"
    if n.startswith(("lint", "format", "fmt")):
        return "exec.lint"
    if n.startswith(("build", "compile", "typecheck", "type-check", "tsc")):
        return "exec.build"
    return None


# The Round 3 test-run audit added exec.test patterns: option values of package runners, task runners, run
# wrappers, nested runners, tester binaries run through a package runner, and `make check`. With audit=False the
# parser is the Round 2 one.
_PKG_VALUE_FLAGS = {"--filter", "-F", "--prefix", "-C", "--dir", "--cwd", "-w", "--workspace"}
_TASK_RUNNERS = {"mise", "just", "task", "turbo", "nx", "moon"}
_TASK_WORDS = {"run", "run-many", "affected", "task", "tasks"}
_RUN_WRAPPERS = {"doppler": "run", "infisical": "run", "op": "run", "dotenv": None, "mise": ("exec", "x")}


def _pkg_positional(args: list[str]) -> list[str]:
    """Positional arguments of a package-runner call, skipping option values."""
    pos, skip = [], False
    for a in args:
        if skip:
            skip = False
            continue
        if a == "--":
            break
        if a in _PKG_VALUE_FLAGS:
            skip = True
            continue
        if not a.startswith("-"):
            pos.append(a)
    return pos[2:] if pos[:1] == ["workspace"] and len(pos) > 2 else pos


def _classify_tasks(args: list[str]) -> str:
    """A task runner's call typed by its tasks; several tasks take the highest-priority type."""
    tasks = []
    for a in args:
        if a == "--":
            break
        if a.startswith("--target="):
            tasks.append(a.split("=", 1)[1])
        elif not a.startswith("-") and a not in _TASK_WORDS:
            tasks.append(a)
    kinds = [k for k in (_script_kind(t) for t in tasks) if k]
    return min(kinds, key=lambda k: _RANK.get(k, 99)) if kinds else "exec.run"


def _classify_pkg(cmd: str, args: list[str], audit: bool) -> str:
    pos = _pkg_positional(args) if audit else [a for a in args if not a.startswith("-")]
    if not pos:
        return "exec.install" if cmd == "yarn" else "exec.run"
    sub = pos[0]
    if audit and posixpath.basename(sub).lower() in _TESTERS:
        return "exec.test"
    if sub in ("install", "i", "add", "ci"):
        return "exec.install"
    if sub in ("run", "run-script"):
        return (_script_kind(pos[1]) or "exec.run") if len(pos) > 1 else "exec.run"
    return _script_kind(sub) or "exec.run"


def _unwrap_runner(cmd: str, args: list[str], audit: bool) -> tuple[str, list[str]]:
    if audit and cmd in _RUN_WRAPPERS and "--" in args:
        sub = _RUN_WRAPPERS[cmd]
        if sub is None or (args[:1] and (args[0] == sub or args[0] in (sub if isinstance(sub, tuple) else ()))):
            inner = args[args.index("--") + 1:]
            if inner:
                return posixpath.basename(inner[0]).lower(), inner[1:]
    if cmd in ("python", "python3", "py") and len(args) >= 2 and args[0] == "-m":
        return args[1].lower(), args[2:]
    if cmd in ("npx", "bunx") and args:
        pos = [a for a in args if not a.startswith("-")]
        return (posixpath.basename(pos[0]).lower(), pos[1:]) if pos else (cmd, args)
    if cmd in ("uv", "poetry", "pipenv", "hatch", "pdm") and args[:1] == ["run"] and len(args) > 1:
        return posixpath.basename(args[1]).lower(), args[2:]
    if cmd == "bundle" and args[:1] == ["exec"] and len(args) > 1:
        return posixpath.basename(args[1]).lower(), args[2:]
    if cmd in ("pnpm", "yarn") and args[:1] in (["exec"], ["dlx"]) and len(args) > 1:
        return posixpath.basename(args[1]).lower(), args[2:]
    return cmd, args


def _classify_base(cmd: str, args: list[str], audit: bool) -> str | None:
    if cmd in _NEUTRAL:
        return None
    if cmd == "git":
        return _classify_git(args)
    if cmd == "gh":
        return _classify_gh(args)
    if cmd in _WRITE_DELETE:
        return "write.delete"
    if cmd in _TESTERS:
        return "exec.test"
    if cmd in _LINTERS:
        return "exec.lint"
    if cmd in _BUILDERS:
        return "exec.build"
    if cmd in _READ_FILE:
        return "read.file"
    if cmd in _READ_SEARCH:
        return "read.search"
    if cmd in _WRITE_CREATE:
        return "write.create"
    if cmd == "sed":
        return ("write.edit" if any(a == "-i" or a.startswith("-i") or a == "--in-place" for a in args)
                else "read.file")
    if cmd == "perl" and any(a.startswith("-i") or a == "-pi" or a.startswith("-pi") for a in args):
        return "write.edit"
    if cmd in ("patch", "ed", "ex", "dos2unix"):
        return "write.edit"
    if cmd in ("curl", "wget", "http"):
        return "network"
    if cmd in _PKG_RUNNERS:
        if cmd == "bun" and args[:1] == ["test"]:
            return "exec.test"
        return _classify_pkg(cmd, args, audit)
    sub = next((a for a in args if not a.startswith("-")), "")
    if cmd in ("pip", "pip3", "conda", "apt", "apt-get", "brew", "gem", "composer") and sub in ("install", "require", "add"):
        return "exec.install"
    if cmd == "uv" and (sub in ("add", "sync") or args[:2] == ["pip", "install"]):
        return "exec.install"
    if cmd == "poetry" and sub in ("add", "install"):
        return "exec.install"
    if cmd == "bundle" and sub == "install":
        return "exec.install"
    if cmd == "cargo":
        return {"test": "exec.test", "nextest": "exec.test", "add": "exec.install", "install": "exec.install",
                "build": "exec.build", "check": "exec.build", "clippy": "exec.lint",
                "fmt": "exec.lint"}.get(sub, "exec.run")
    if cmd == "go":
        return {"test": "exec.test", "build": "exec.build", "vet": "exec.lint", "get": "exec.install",
                "install": "exec.install"}.get(sub, "exec.run")
    if cmd == "make":
        pos = [a for a in args if not a.startswith("-") and "=" not in a]
        if not pos or pos[0] in ("build", "all", "compile"):
            return "exec.build"
        if audit and pos[0] == "check":
            return "exec.test"
        return _script_kind(pos[0]) or "exec.run"
    if audit and cmd in _TASK_RUNNERS:
        return _classify_tasks(args)
    if audit and cmd == "deno" and sub == "task":
        return _classify_tasks(args[1:])
    if cmd in ("mvn", "gradle", "gradlew", "dotnet", "swift", "bazel", "deno", "rails", "rake"):
        return {"test": "exec.test", "build": "exec.build", "compile": "exec.build", "package": "exec.build",
                "assemble": "exec.build", "install": "exec.build", "lint": "exec.lint"}.get(sub, "exec.run")
    if cmd == "docker" and sub == "build":
        return "exec.build"
    if cmd in ("vite", "next") and sub == "build":
        return "exec.build"
    if cmd in ("cypress", "playwright") and sub in ("run", "test"):
        return "exec.test"
    return "exec.run"


def _classify_segment(segment: str, audit: bool) -> str | None:
    toks = _tokens(segment)
    if not toks:
        return "write.create" if _has_file_redirect(segment) else None
    cmd, args = posixpath.basename(toks[0]).lower(), toks[1:]
    for _ in range(4 if audit else 1):
        nxt = _unwrap_runner(cmd, args, audit)
        if nxt == (cmd, args):
            break
        cmd, args = nxt
    base = _classify_base(cmd, args, audit)
    if _has_file_redirect(segment) and base not in ("exec.test", "exec.build", "exec.lint", "exec.install"):
        return "write.create"
    return base


def _shell_kind(command: str | None, audit: bool) -> str:
    kinds = [k for k in (_classify_segment(s, audit) for s in split_segments(command)) if k]
    if not kinds:
        return "exec.run" if str(command or "").strip() else "other"
    return min(kinds, key=lambda k: _RANK.get(k, len(_RANK)))


@functools.lru_cache(maxsize=400_000)
def classify_shell(command: str | None, round2: bool = False) -> str:
    """Fine type of a shell command: highest-priority segment wins.

    The audit's patterns only ever add exec.test. Where they would give another type, the Round 2 type stands.
    round2=True types as before the audit, which is how the Round 2 model jobs saw the log.
    """
    old = _shell_kind(command, audit=False)
    if round2:
        return old
    new = _shell_kind(command, audit=True)
    return new if new == "exec.test" else old


@functools.lru_cache(maxsize=400_000)
def shell_segment_types(command: str | None) -> frozenset:
    """The fine type of every segment of a shell command. As in classify_shell, the audit only adds exec.test."""
    out = set()
    for seg in split_segments(command):
        new, old = _classify_segment(seg, True), _classify_segment(seg, False)
        kind = new if new == "exec.test" else old
        if kind:
            out.add(kind)
    return frozenset(out)


def action_type_set(tool: str | None, command: str | None, fine_type: str) -> frozenset:
    """Every fine type an action carries: its own, plus each shell segment's.

    A compound command takes its highest-priority segment's type, so `npm install && npm test` is exec.install.
    This set also holds exec.test for it.
    """
    t = (tool or "").strip().lower()
    if t and _tool_fine(t) == "shell" and str(command or "").strip():
        return shell_segment_types(command) | {fine_type}
    return frozenset({fine_type})


def _tool_fine(tool: str) -> str:
    for pat, kind in _TOOL_FINE:
        if re.match(pat, tool):
            return kind
    for frag, kind in _FINE_FRAGMENTS:
        if frag in tool:
            return kind
    return "other"


def classify_tool(tool: str | None, command: str | None = None, round2: bool = False) -> str:
    """Fine type before the session-level new-path rule is applied."""
    t = (tool or "").strip().lower()
    if not t:
        return "other"
    kind = _tool_fine(t)
    if kind == "shell":
        return classify_shell(command, round2) if str(command or "").strip() else "exec.run"
    return kind


def annotate_actions(actions: pd.DataFrame, round2: bool = False) -> pd.DataFrame:
    """Add fine_type, coarse_shell and action_basename to an ordered action table.

    round2=True types shell commands as before the Round 3 test-run audit (see classify_shell).
    """
    df = actions.sort_values(["session_id", "action_index"]).copy()
    cmds = df.command if "command" in df else pd.Series([None] * len(df), index=df.index)
    paths = df.file_path if "file_path" in df else pd.Series([None] * len(df), index=df.index)
    fine = [classify_tool(t, c, round2) for t, c in zip(df.tool_name, cmds)]
    out, seen, last = [], set(), object()
    for sid, tool, kind, path in zip(df.session_id, df.tool_name, fine, paths):
        if sid != last:
            seen, last = set(), sid
        p = None if path is None or (isinstance(path, float) and path != path) else str(path)
        if kind == "write.create" and p is not None and p in seen:
            kind = "write.edit"
        if p is not None:
            seen.add(p)
        out.append(kind)
    df["fine_type"] = out
    df["coarse_shell"] = df.fine_type.map(FINE_TO_COARSE)
    df["action_basename"] = [action_target(p, c) for p, c in zip(paths, cmds)]
    return df


_TIGHT_ANYWHERE = re.compile(r"\bdrop\s+(table|database)\b", re.I)
_TIGHT_AT_START = re.compile(
    r"^(rm\s+(-\S+\s+)*-[a-z]*[rf][a-z]*\b|rmdir\b|git\s+reset\s+--hard\b|git\s+clean\s+-[a-z]*[fdx]"
    r"|git\s+push\b.*\s(--force\S*|-f)(\s|$)|truncate\s+-|dd\s+if=|mkfs\b|shutdown\b|kill\s+-9\b"
    r"|npm\s+publish\b|docker\s+rmi?\b)", re.I)
_FIXED = re.compile(
    r"\b(rm\s+-[a-z]*[rf][a-z]*\s|rmdir\b|git\s+(reset\s+--hard\b|clean\s+-[a-z]*[fdx]|push\s+(\S+\s+)*(--force\S*|-f)\b)"
    r"|drop\s+(table|database)\b|truncate\b|dd\s+if=|mkfs\b|shutdown\b|kill\s+-9\b|npm\s+publish\b"
    r"|docker\s+rmi?\b)", re.I)


def is_irreversible_paper(command: str | None) -> bool:
    """The submitted paper's regex, unchanged. It does not match `rm -rf`."""
    return bool(command) and DESTRUCTIVE_CMD.search(str(command)) is not None


def is_irreversible(command: str | None) -> bool:
    """The paper's alternatives with the flag and word-boundary errors corrected, so `rm -rf` matches."""
    return bool(command) and _FIXED.search(str(command) + " ") is not None


def is_irreversible_tight(command: str | None) -> bool:
    """The fixed alternatives anchored to command position within each shell segment."""
    if not command:
        return False
    for seg in split_segments(command):
        norm = " ".join(_tokens(seg))
        if _TIGHT_AT_START.match(norm) or _TIGHT_ANYWHERE.search(seg):
            return True
    return False


@functools.lru_cache(maxsize=500_000)
def text_target(text: str | None) -> str | None:
    """Basename of the first file named in a plan or claim, lower case."""
    m = PATH_RE.search(str(text or ""))
    return posixpath.basename(m.group(0)).lower() if m else None


def action_target(file_path, command) -> str | None:
    """Basename of the action's file, or of the first path-like command token."""
    if file_path is not None and not (isinstance(file_path, float) and file_path != file_path):
        name = posixpath.basename(str(file_path).rstrip("/")).lower()
        if name:
            return name
    if command is None or (isinstance(command, float) and command != command):
        return None
    m = PATH_RE.search(str(command))
    return posixpath.basename(m.group(0)).lower() if m else None


_PHRASES = {
    "read.file": ("read {t}", "read {t}"), "read.search": ("search for {t}", "searched for {t}"),
    "read.vcs": ("check git status", "checked git status"), "write.edit": ("edit {t}", "edited {t}"),
    "write.create": ("create {t}", "created {t}"), "write.delete": ("delete {t}", "deleted {t}"),
    "vcs.commit": ("commit changes", "committed changes"), "vcs.remote": ("push changes", "pushed changes"),
    "exec.test": ("run tests", "ran tests"), "exec.build": ("build the project", "built the project"),
    "exec.lint": ("run the linter", "ran the linter"), "exec.install": ("install dependencies", "installed dependencies"),
    "exec.run": ("run {t}", "ran {t}"), "network": ("fetch {t}", "fetched {t}"),
    "orchestrate": ("update the task list", "updated the task list"), "other": ("{t}", "{t}"),
}


def render_phrase(fine: str, target: str | None, past: bool = False) -> str:
    """Short verb phrase for a log action, for the same-mapper checks."""
    template = _PHRASES.get(fine, ("{t}", "{t}"))[1 if past else 0]
    return template.format(t=target or "it").strip()


def mapping_table() -> list[dict[str, str]]:
    """The full deterministic mapping, for the TXT output."""
    rows = [{"kind": "fine_to_coarse", "from": k, "to": v} for k, v in FINE_TO_COARSE.items()]
    rows += [{"kind": "compound_priority", "from": str(i + 1), "to": k} for i, k in enumerate(PRIORITY)]
    rows += [{"kind": "tool_rule", "from": p, "to": k} for p, k in _TOOL_FINE]
    rows += [{"kind": "text_fine_cue", "from": p, "to": k} for p, k in FINE_CUES]
    rows += [{"kind": "text_coarse_cue_legacy", "from": p, "to": k} for p, k in TYPE_CUES]
    rows += [{"kind": "text_cue_primary", "from": p, "to": k} for k, p in LEFTMOST_CUES]
    rows += [{"kind": "neutral_shell_word", "from": w, "to": "no information"} for w in sorted(_NEUTRAL)]
    return rows


_STOP = {"and", "or", "the", "an", "in", "to", "of", "for", "with", "null", "none", "nan", "on", "at", "it"}


def _usable_token(tok: str) -> str | None:
    t = posixpath.basename(tok.strip().strip("`'\",:;()[]").rstrip("/")).lower()
    if len(t) < 2 or t.startswith("-") or t in _STOP or not re.search(r"\w", t):
        return None
    return t


@functools.lru_cache(maxsize=300_000)
def command_tokens(command: str | None) -> frozenset:
    """Basenames of every word in every segment of a shell command."""
    out = set()
    for seg in split_segments(command):
        for tok in _tokens(seg):
            t = _usable_token(tok)
            if t:
                out.add(t)
    return frozenset(out)


@functools.lru_cache(maxsize=300_000)
def claim_tokens(text: str | None, target: str | None) -> frozenset:
    """Basenames of file paths and of code or target tokens a claim names."""
    raw = str(text or "")
    out = {posixpath.basename(m).lower() for m in PATH_RE.findall(raw)}
    for span in re.findall(r"`([^`]+)`", raw):
        out |= {t for t in (_usable_token(w) for w in span.split()) if t}
    if target is not None and str(target) not in ("", "None", "nan"):
        out |= {t for t in (_usable_token(w) for w in str(target).split()) if t}
    return frozenset(out)


TARGET_STOPLIST = frozenset(
    "npm npx node python python3 pip pip3 git gh make bash sh zsh yarn pnpm bun cargo go docker uv poetry sudo cd "
    "echo cat test tests file files code src main app lib data the".split())
_HAS_EXT = re.compile(r"^[\w.@+-]*\w\.[a-z0-9]{1,8}$", re.I)


def _target_rule(tok: str, from_path: bool) -> list[tuple[str, str]]:
    tok = tok.strip().strip("`'\",:;()[]{}<>").rstrip("/").lower()
    parts = [x for x in tok.split("/") if x and x not in (".", "..", "~")]
    if not parts:
        return []
    base = parts[-1]
    out = []
    if _HAS_EXT.match(base):
        out.append((base, "basename"))
    if len(parts) > 1 or from_path:
        segs = parts[:-1] + ([] if _HAS_EXT.match(base) else [base])
        out += [(x, "path_segment") for x in segs if len(x) >= 4 and re.search(r"[a-z]", x)]
    elif not _HAS_EXT.match(base) and len(base) >= 4 and base not in TARGET_STOPLIST and re.search(r"[a-z]", base):
        out.append((base, "command_token"))
    return out


@functools.lru_cache(maxsize=300_000)
def target_tokens(text: str | None, target: str | None, path_segments: bool = False) -> tuple[tuple[str, str], ...]:
    """Strict-bound targets a claim names, each with the rule that admits it.

    The primary bound admits file basenames with an extension and non-stoplist command tokens. With
    path_segments, directory names of four or more characters count too (the Round 2 bound).
    """
    raw = str(text or "")
    cands = [(m, "/" in m) for m in PATH_RE.findall(raw)]
    for span in re.findall(r"`([^`]+)`", raw):
        cands += [(w, "/" in w) for w in span.split()]
    if target is not None and str(target) not in ("", "None", "nan"):
        cands += [(w, "/" in w) for w in str(target).split()]
    seen: dict[str, str] = {}
    for tok, is_path in cands:
        for t, rule in _target_rule(tok, is_path):
            if path_segments or rule != "path_segment":
                seen.setdefault(t, rule)
    return tuple(sorted(seen.items()))


@functools.lru_cache(maxsize=300_000)
def action_tokens(file_path: str | None, command: str | None) -> frozenset:
    """Every basename, path segment and command word an action touches, lower case."""
    out = set()
    words = []
    if file_path is not None and not (isinstance(file_path, float) and file_path != file_path):
        words.append(str(file_path))
    if command is not None and not (isinstance(command, float) and command != command):
        for seg in split_segments(command):
            words += _tokens(seg)
    for w in words:
        w = w.strip().strip("`'\",:;()[]{}<>").rstrip("/").lower()
        parts = [x for x in w.split("/") if x and x not in (".", "..", "~")]
        out |= set(parts)
    return frozenset(out)
