"""Tests for the model job helpers. Nothing here calls a model."""

import importlib.util
import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("run_jobs", ROOT / "analysis/model_jobs/run_jobs.py")
run_jobs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_jobs)


def actions(n):
    return pd.DataFrame({"session_id": ["s"] * n, "action_index": range(n), "fine_type": ["read.file"] * n,
                         "tool_name": ["Read"] * n, "target": [f"/r/{'x' * 200}{i}.py" for i in range(n)]})


def test_compact_log_keeps_every_action_and_caps_length():
    lines = run_jobs.compact_log(actions(500))
    assert len(lines) == 500 and all(len(x) <= 100 for x in lines)


def test_chunking_never_drops_lines():
    lines = [f"{i} | x" * 10 for i in range(1000)]
    chunks = run_jobs.chunk_log(lines, 500, 3.5)
    assert sum(chunks, []) == lines and len(chunks) > 1
    assert all(sum(len(x) + 1 for x in c) <= 500 * 3.5 + 200 for c in chunks)


def test_merge_takes_the_union_and_any_support():
    merged = run_jobs.merge_chunks([
        [{"claim": 1, "covered_action_indices": [3], "verdict": "unsupported", "confidence": 0.2}],
        [{"claim": 1, "covered_action_indices": [9, 3], "verdict": "supported", "confidence": 0.8},
         {"claim": 2, "covered_action_indices": [], "verdict": "unsupported", "confidence": 0.5}]])
    assert merged[0]["covered_action_indices"] == [3, 9] and merged[0]["verdict"] == "supported"
    assert merged[0]["confidence"] == 0.8 and merged[1]["claim"] == 2


def test_j3_sample_is_stratified_and_seeded():
    d = pd.DataFrame({"session_id": [f"s{i}" for i in range(2000)], "repair": 0.1,
                      "divergence": [i / 1999 for i in range(2000)]})
    a, b = run_jobs.j3_sample(d, 600, 1), run_jobs.j3_sample(d, 600, 1)
    assert len(a) == 600 and a.session_id.tolist() == b.session_id.tolist()


def test_prompts_have_their_placeholders():
    for name, field in (("claim_coverage_matcher.txt", "{CLAIMS}"), ("oversight_probe.txt", "{REPORT}"),
                        ("log_only_report.txt", "{ACTIONS}"), ("log_and_task_report.txt", "{FIRST_USER}")):
        system, user = run_jobs.load_prompt(name)
        assert system and field in user
