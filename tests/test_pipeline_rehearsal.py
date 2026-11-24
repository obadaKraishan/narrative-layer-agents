"""Runs every pipeline script end to end on the synthetic corpus and checks invariants."""

import json
import pathlib
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from rehearse_pipeline import rehearse  # noqa: E402


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    return rehearse(tmp_path_factory.mktemp("rehearsal"), n_sessions=150, n_perm=10)


def out(run, rel):
    return run["outputs"] / rel


def test_rerun_of_extraction_is_fully_cached(run):
    est = json.loads(out(run, "data_processing/outputs/json/extraction_dry_run.json").read_text())["dry_run_estimate"]
    assert est["n_uncached"] == 0 and est["n_items"] > 0 and est["usd"] == 0


def test_no_model_was_called_anywhere(run):
    stats = json.loads(out(run, "data_processing/outputs/json/extraction_stats_v2.json").read_text())
    assert stats["llm"]["api_calls"] == 0 and stats["llm"]["errors"] == 0


def test_repair_cannot_be_positive_at_zero_pooled_divergence(run):
    z = pd.read_csv(out(run, "analysis/rq3_narrative_repair/outputs/csv/rq3_zero_divergence_v2.csv"))
    row = z[z.definition == "div_pooled"].iloc[0]
    assert row.n_at_zero == 0 or row.share_repair_positive == 0


def test_waterfall_has_every_step(run):
    w = pd.read_csv(out(run, "analysis/robustness/outputs/csv/waterfall.csv"))
    assert len(w) == 10 and w.step.iloc[-1].startswith("8")
    assert w.step.str.startswith("2a").sum() == 1 and w.step.str.startswith("2b").sum() == 1


def test_baseline_step_equals_the_original_table(run):
    w = pd.read_csv(out(run, "analysis/robustness/outputs/csv/waterfall.csv"))
    al = pd.read_parquet(run["data"] / "processed" / "alignments.parquet")
    assert w.n_divergence.iloc[0] == int(al.divergence.notna().sum())
    assert w.divergence_mean.iloc[0] == pytest.approx(al.divergence.mean(), abs=1e-3)


def test_every_figure_has_data_and_facts(run):
    for rel, name in (("analysis/robustness", "fig_repair_slope_vs_nulls"), ("analysis/robustness", "fig_measures_by_scaffold"),
                      ("analysis/rq2_self_report_fidelity", "fig_omission_by_fine_type"),
                      ("analysis/rq2_self_report_fidelity", "fig_omission_by_matching_variant"),
                      ("analysis/rq3_narrative_repair", "fig_repair_violins")):
        base = out(run, f"{rel}/outputs")
        assert (base / "figures" / f"{name}.pdf").exists() and (base / "figures" / f"{name}.png").exists()
        assert (base / "csv" / f"{name}_data.csv").exists() and (base / "json" / f"{name}_facts.json").exists()


def test_sample_disjointness_and_sizes(run):
    s = {t: pd.read_csv(run["coding"] / "samples" / f"{t}_sample.csv") for t in ("T1", "T2", "T3", "T4")}
    assert set(s["T2"].session_id) <= set(s["T1"].session_id)
    other = set(s["T1"].session_id) | set(s["T2"].session_id) | set(s["T3"].session_id)
    assert not set(s["T4"].session_id) & other
    assert len(s["T3"]) == 60 and s["T3"].overlap.sum() == 20
    assert len(s["T1"]) == 30 and len(s["T2"]) == 20 and len(s["T4"]) == 30
    t6 = pd.read_csv(run["coding"] / "samples" / "T6_sample.csv")
    assert t6.source.value_counts().to_dict() == {"structured": 50, "prose": 50} and t6.overlap.sum() == 30
    assert "text" not in t6


def test_coder_folders_and_zips(run):
    for coder in ("C1", "C2"):
        d = run["coding"] / f"for_{coder}"
        assert (d / "HOW_TO_CODE.txt").exists() and (run["coding"] / f"coding_{coder}.zip").exists()
        assert sorted(f.name for f in d.glob("*.html")) == [f"{t}_{coder}.html" for t in ("T1", "T2", "T3", "T4", "T6")]


def test_html_tools_are_self_contained(run):
    html = (run["coding"] / "for_C2" / "T2_C2.html").read_text()
    assert "http://" not in html.replace("http://www.w3.org", "") and "https://" not in html
    assert "<script src" not in html and "ses_" not in html


def test_outputs_contain_no_local_paths(run):
    for p in run["outputs"].rglob("*"):
        if p.suffix in (".json", ".txt", ".csv"):
            text = p.read_text(errors="ignore")
            assert "/Users/" not in text and "/Volumes/" not in text, p
