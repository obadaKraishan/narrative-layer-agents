"""Tests for paths, configuration, logging, IO and repository hygiene."""

import json
import os
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src import paths  # noqa: E402
from src.config import Config, ConfigError, load_config  # noqa: E402
from src.io_utils import (  # noqa: E402
    read_csv, read_json, run_manifest, save_csv, save_json, save_txt, sha256_file,
)
from src.logging_utils import fmt_secs, fmt_value, is_identifier_key, start_run  # noqa: E402
from src.paths import Outputs  # noqa: E402


# paths

class TestPaths:
    def test_repo_root_contains_the_markers(self):
        for marker in ("config/config.yaml", "src/paths.py", "requirements.txt"):
            assert (paths.REPO_ROOT / marker).exists(), f"{marker} missing from repo root"

    def test_every_declared_directory_is_inside_the_repo(self):
        dirs = [paths.LOGS_DIR]
        if not os.environ.get("NLA_DATA_DIR"):
            dirs += [paths.DATA_RAW, paths.DATA_INTERIM, paths.DATA_PROCESSED, paths.DATA_CACHE]
        for d in dirs:
            assert paths.REPO_ROOT in d.parents, f"{d} escapes the repo root"

    def test_find_repo_root_is_stable_from_anywhere(self):
        assert paths.find_repo_root(paths.DATA_RAW) == paths.REPO_ROOT
        assert paths.find_repo_root(paths.SRC_DIR / "paths.py") == paths.REPO_ROOT

    def test_ensure_dirs_is_idempotent(self):
        paths.ensure_dirs()
        assert paths.ensure_dirs() == []

    def test_rel_never_returns_an_absolute_path_inside_the_repo(self):
        assert not paths.rel(paths.DATA_PROCESSED).startswith("/")

    def test_outputs_builds_the_four_subdirectories(self, tmp_path):
        out = Outputs(tmp_path / "run_rq1.py", base=tmp_path)
        for p in (out.csv("a.csv"), out.json("b.json"), out.txt("c.txt"), out.figure("d.png")):
            assert p.parent.exists()
        assert out.csv("a.csv").parent.name == "csv"
        assert out.figure("d.png").parent.name == "figures"

    def test_outputs_does_not_create_unused_subdirectories(self, tmp_path):
        out = Outputs(tmp_path / "s.py", base=tmp_path)
        out.csv("a.csv")
        assert not (tmp_path / "outputs" / "figures").exists()


# config

class TestConfig:
    def test_real_config_loads(self):
        cfg = load_config()
        assert isinstance(cfg, Config)
        assert cfg.run.seed and cfg.run.n_runs >= 1

    def test_hashes_are_recorded(self):
        cfg = load_config()
        assert len(cfg.config_hash) == 64 and len(cfg.corpora_hash) == 64

    def test_every_corpus_declares_a_licence(self):
        cfg = load_config()
        for c in cfg.corpora.values():
            assert c.licence, f"{c.key} has no licence recorded; the paper must cite one"

    def test_corpus_lookup_error_lists_known_keys(self):
        cfg = load_config()
        with pytest.raises(ConfigError, match="Known keys"):
            cfg.corpus("does_not_exist")

    def test_branch_name_is_not_treated_as_a_pin(self):
        """A branch is a moving target and must not count as a pin."""
        cfg = load_config()
        c = cfg.corpus("swechat")
        unpinned = type(c)(**{**c.__dict__, "revision": "main"})
        assert unpinned.is_pinned is False

    def test_every_enabled_corpus_is_pinned_to_a_commit(self):
        for c in load_config().enabled_corpora:
            assert c.is_pinned, f"{c.key} revision '{c.revision}' is not a commit SHA"

    def test_commit_sha_counts_as_pinned(self, tmp_path):
        cfg = load_config()
        c = cfg.corpus("swechat")
        pinned = type(c)(**{**c.__dict__, "revision": "8b21f0c4de"})
        assert pinned.is_pinned is True

    def test_provenance_block_carries_what_the_report_needs(self):
        cfg = load_config()
        prov = cfg.provenance()
        for key in ("seed", "config_sha256", "extractor_snapshot", "corpus_revisions"):
            assert key in prov

    def test_bad_alpha_is_rejected(self, tmp_path):
        bad = tmp_path / "config.yaml"
        good = load_config().config_path.read_text()
        bad.write_text(good.replace("alpha: 0.05", "alpha: 1.5"))
        with pytest.raises(ConfigError, match="alpha"):
            load_config(config_path=bad)

    def test_too_few_bootstrap_resamples_is_rejected(self, tmp_path):
        bad = tmp_path / "config.yaml"
        bad.write_text(load_config().config_path.read_text()
                       .replace("bootstrap_resamples: 5000", "bootstrap_resamples: 50"))
        with pytest.raises(ConfigError, match="bootstrap_resamples"):
            load_config(config_path=bad)

    def test_placeholder_snapshots_rejected_under_strict_llm(self, tmp_path):
        """A REPLACE_WITH_* snapshot must fail before any model is called."""
        bad = tmp_path / "config.yaml"
        bad.write_text(load_config().config_path.read_text()
                       .replace('"claude-haiku-4-5-20251001"',
                                '"REPLACE_WITH_DATED_SNAPSHOT_ID"'))
        with pytest.raises(ConfigError, match="placeholder"):
            load_config(config_path=bad, strict_llm=True)

    def test_matching_section_names_the_primary_matcher(self, tmp_path):
        m = load_config().matching
        assert m.primary in ("j1", "strict", "lenient") and 0 < m.j1_primary_f1 <= 1
        assert m.primary not in m.others and len(m.others) == 2
        bad = tmp_path / "config.yaml"
        bad.write_text(load_config().config_path.read_text().replace(f"primary: {m.primary}", "primary: one_to_one"))
        with pytest.raises(ConfigError, match="matching.primary"):
            load_config(config_path=bad)

    def test_real_config_has_no_placeholders(self):
        assert not load_config().llm.has_placeholders

    def test_missing_file_message_is_actionable(self, tmp_path):
        with pytest.raises(ConfigError, match="Fix:"):
            load_config(config_path=tmp_path / "nope.yaml")


# logging

class TestLogging:
    def test_run_writes_a_log_file(self, tmp_path):
        run = start_run(__file__, load_config(), log_dir=tmp_path, echo=False)
        run.config_block({"corpus": "test"})
        with run.step("doing a thing", total=1) as st:
            st.detail("done")
        run.summary({"rows": 3})
        run.done()
        text = run.log_path.read_text()
        for block in ("CONFIG", "[1/1]", "SUMMARY", "DONE in"):
            assert block in text

    def test_steps_number_themselves(self, tmp_path):
        run = start_run(__file__, log_dir=tmp_path, echo=False)
        for i in range(3):
            with run.step(f"step {i}", total=3 if i == 0 else None):
                pass
        run.done()
        text = run.log_path.read_text()
        assert "[1/3]" in text and "[2/3]" in text and "[3/3]" in text

    def test_seed_is_not_thousands_separated(self, tmp_path):
        run = start_run(__file__, load_config(), log_dir=tmp_path, echo=False)
        run.config_block()
        run.done()
        assert "20,260,910" not in run.log_path.read_text()

    def test_identifier_keys_detected(self):
        assert is_identifier_key("seed") and is_identifier_key("git_commit")
        assert not is_identifier_key("sessions in")

    def test_fmt_value_still_formats_counts(self):
        assert fmt_value("sessions", 5851) == "5,851"
        assert fmt_value("seed", 20260910) == "20260910"

    def test_fail_exits_non_zero_with_a_fix(self, tmp_path):
        run = start_run(__file__, log_dir=tmp_path, echo=False)
        with pytest.raises(SystemExit) as e:
            run.fail("something broke", fix="do the thing")
        assert e.value.code == 1
        assert "Fix: do the thing" in run.log_path.read_text()

    def test_fmt_secs(self):
        assert fmt_secs(3.24) == "3.2s"
        assert fmt_secs(363) == "6m03s"
        assert fmt_secs(7205) == "2h00m"


# io

class TestIO:
    def test_csv_round_trip_from_list_of_dicts(self, tmp_path):
        rows = [{"session_id": "s1", "divergence": 0.4}, {"session_id": "s2", "divergence": 0.7}]
        p = save_csv(rows, tmp_path / "a.csv")
        back = read_csv(p)
        assert [r["session_id"] for r in back] == ["s1", "s2"]

    def test_csv_keeps_columns_that_appear_late(self, tmp_path):
        rows = [{"a": 1}, {"a": 2, "b": 3}]
        back = read_csv(save_csv(rows, tmp_path / "b.csv"))
        assert "b" in back[0], "a column introduced by a later row was dropped"

    def test_csv_accepts_a_dataframe(self, tmp_path):
        pd = pytest.importorskip("pandas")
        df = pd.DataFrame({"x": [1, 2], "y": ["a", "b"]})
        assert len(read_csv(save_csv(df, tmp_path / "c.csv"))) == 2

    def test_json_attaches_provenance(self, tmp_path):
        cfg = load_config()
        man = run_manifest(cfg=cfg, inputs=[cfg.config_path])
        p = save_json({"mean": 0.31}, tmp_path / "r.json", manifest=man)
        obj = read_json(p)
        assert obj["_provenance"]["config_sha256"] == cfg.config_hash
        assert obj["mean"] == 0.31

    def test_json_encodes_numpy_scalars(self, tmp_path):
        np = pytest.importorskip("numpy")
        p = save_json({"m": np.float64(0.31), "n": np.int64(5709),
                       "arr": np.array([1, 2])}, tmp_path / "n.json")
        obj = read_json(p)
        assert obj["m"] == pytest.approx(0.31) and obj["n"] == 5709 and obj["arr"] == [1, 2]

    def test_json_encodes_nan_as_null(self, tmp_path):
        p = save_json({"x": float("nan")}, tmp_path / "nan.json")
        assert json.loads(p.read_text())["x"] is None

    def test_manifest_hashes_its_inputs(self, tmp_path):
        f = tmp_path / "in.csv"
        f.write_text("a,b\n1,2\n")
        man = run_manifest(inputs=[f])
        assert man["inputs"][0]["sha256"] == sha256_file(f)[:16]

    def test_writes_are_atomic(self, tmp_path):
        p = tmp_path / "atomic.txt"
        save_txt("hello", p)
        assert p.read_text() == "hello\n"
        assert not list(tmp_path.glob("*.tmp-write")), "temporary file was left behind"

    def test_txt_always_ends_with_a_newline(self, tmp_path):
        assert save_txt("no newline", tmp_path / "t.txt").read_text().endswith("\n")

    def test_writers_register_with_the_run_logger(self, tmp_path):
        run = start_run(__file__, log_dir=tmp_path, echo=False)
        save_csv([{"a": 1}], tmp_path / "x.csv", run)
        save_json({"a": 1}, tmp_path / "x.json", run)
        save_txt("a", tmp_path / "x.txt", run)
        run.done()
        text = run.log_path.read_text()
        assert "WROTE" in text
        assert text.count("x.") >= 3, "not every written file appeared in the WROTE block"


# repository hygiene

class TestRepositoryHygiene:
    def test_no_directory_holds_more_than_four_scripts(self):
        for d in ("setup", "data_collection", "data_processing", "codebook", "validation"):
            n = len(list((paths.REPO_ROOT / d).glob("*.py")))
            assert n <= 4, f"{d}/ has {n} scripts; each stage is capped at four"

    def test_each_research_question_has_exactly_one_script(self):
        for d in sorted((paths.REPO_ROOT / "analysis").glob("rq*")):
            assert len(list(d.glob("run_rq*.py"))) == 1, f"{d.name} should hold one script"

    def test_src_holds_no_runnable_scripts(self):
        """src/ is a library. Nothing in it may be a numbered pipeline step."""
        for f in (paths.REPO_ROOT / "src").glob("*.py"):
            assert not f.name[:2].isdigit(), f"{f.name} looks like a pipeline script"

    def test_gitignore_excludes_data_and_secrets(self):
        gi = (paths.REPO_ROOT / ".gitignore").read_text()
        for pattern in ("data/", ".env", "logs/"):
            assert pattern in gi, f"{pattern} is not gitignored"

    def test_env_example_contains_no_real_secrets(self):
        example = paths.REPO_ROOT / ".env.example"
        if not example.exists():
            pytest.skip(".env.example not created yet")
        for line in example.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                _, _, value = line.partition("=")
                assert len(value.strip().strip('"')) < 12, \
                    f"{line.split('=')[0]} looks like a real key, not a placeholder"
