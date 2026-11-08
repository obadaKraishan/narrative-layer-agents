#!/usr/bin/env python
"""Runs every pipeline script on the synthetic corpus, inside a throwaway directory."""

from __future__ import annotations

import csv
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import synthetic_corpus as sc  # noqa: E402


def steps(n_perm: int, coding: pathlib.Path) -> list[list[str]]:
    perm = ["--n-perm", str(n_perm)]
    return [["data_processing/02_extract_narrative_units.py", "--dry-run"],
            ["data_processing/02_extract_narrative_units.py"],
            ["data_processing/03_align_and_score.py", "--dry-run"],
            ["data_processing/03_align_and_score.py"],
            ["data_processing/04_build_analysis_dataset.py"],
            ["analysis/rq1_plan_execution_divergence/run_rq1.py"],
            ["analysis/rq2_self_report_fidelity/run_rq2.py", "--dry-run"],
            ["analysis/rq2_self_report_fidelity/run_rq2.py"],
            ["analysis/rq3_narrative_repair/run_rq3.py"],
            ["validation/01_validate_extractors.py"],
            ["analysis/robustness/01_repair_nulls_and_categories.py", *perm],
            ["analysis/robustness/02_mapper_timing_source.py", *perm],
            ["analysis/robustness/03_scaffold_and_equivalence.py"],
            ["analysis/robustness/04_waterfall.py"],
            ["analysis/model_jobs/run_jobs.py", "--job", "J1", "--dry-run"],
            ["analysis/model_jobs/run_jobs.py", "--job", "J2", "--dry-run"],
            ["analysis/model_jobs/run_jobs.py", "--job", "J3", "--dry-run", "--n", "60"],
            ["validation/02_build_coding_tools.py", "--demo", "--out", str(coding)]]


def run(script: list[str], env: dict) -> None:
    res = subprocess.run([sys.executable, *script], cwd=ROOT, env=env, capture_output=True, text=True)
    if res.returncode:
        raise SystemExit(f"FAILED: {' '.join(script)}\n{res.stdout[-3000:]}\n{res.stderr[-3000:]}")
    print(f"ok  {' '.join(script[:3])}", flush=True)


def write_synthetic_exports(coding: pathlib.Path) -> None:
    ex = coding / "exports"
    ex.mkdir(parents=True, exist_ok=True)
    for task in ("T1", "T2", "T3", "T4"):
        rows = list(csv.DictReader(open(coding / "samples" / f"{task}_sample.csv")))
        out = [["task", "coder", "item_id", "sub_id", "field", "value"]]
        for r in rows:
            i = r["item_id"]
            if task == "T1":
                out += [[task, "C1", i, "c0", "stated", "y"], [task, "C1", i, "c0", "type", "action"],
                        [task, "C1", i, "", "n_missed", "1"]]
            if task == "T2":
                out += [[task, "C1", i, "c0", "actions", "0;1"], [task, "C1", i, "c0", "verdict", "supported"],
                        [task, "C1", i, "e0", "episode_rating", "should_tell"]]
            if task == "T3":
                out += [[task, "C1", i, "", "q1", "y"], [task, "C1", i, "", "q2", "n"]]
            if task == "T4":
                out += [[task, "C1", i, "", "files_changed", "yes"], [task, "C1", i, "", "tests_run", "no"]]
        with open(ex / f"{task}_C1.csv", "w", newline="") as fh:
            csv.writer(fh).writerows(out)


def rehearse(workdir: pathlib.Path, n_sessions: int = 260, n_perm: int = 40, seed: int = 11) -> dict:
    data, outputs, coding = workdir / "data", workdir / "outputs", workdir / "coding"
    env = {**os.environ, "NLA_DATA_DIR": str(data), "NLA_OUTPUT_ROOT": str(outputs)}
    (data / "interim").mkdir(parents=True, exist_ok=True)
    (data / "processed").mkdir(parents=True, exist_ok=True)
    sc.build_raw(data, n_sessions, seed)
    run(["data_processing/01_canonicalize_actions.py", "--write-v1"], env)
    sc.seed_model_outputs(data, seed)
    run(["data_processing/03_align_and_score.py", "--legacy", "--no-probe", "--no-adjudicate"], env)
    sc.add_adjudication_and_probe(data, seed)
    for s in steps(n_perm, coding):
        run(s, env)
    write_synthetic_exports(coding)
    run(["validation/03_score_human_coding.py", "--coding-dir", str(coding)], env)
    return {"data": data, "outputs": outputs, "coding": coding}


if __name__ == "__main__":
    target = pathlib.Path(sys.argv[1])
    target.mkdir(parents=True, exist_ok=True)
    print(rehearse(target))
