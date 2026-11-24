#!/usr/bin/env python
"""Applies each correction in turn, from the paper's definitions to the primary specification."""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import load_config                                  # noqa: E402
from src.io_utils import run_manifest, save_csv, save_json, save_txt  # noqa: E402
from src.logging_utils import fmt_int, start_run                    # noqa: E402
from src.measures import WATERFALL, load_tables, session_repo, waterfall_row  # noqa: E402
from src.paths import DATA_DIR, DATA_INTERIM, DATA_PROCESSED, DATA_RAW, Outputs, rel  # noqa: E402
from src.stats_utils import bootstrap_ci                            # noqa: E402

OUT = Outputs(__file__)
PAPER = {"n_divergence": 2646, "divergence_mean": 0.357, "divergence_median": 0.333, "n_repair": 2327,
         "repair_mean": 0.105, "repair_median": 0.0, "repair_share_positive": 0.387, "b_all": 0.771, "rho_all": 0.548,
         "n_omission": 5115, "omission_mean": 0.906, "omission_median": 0.949}
TOL = {"n_divergence": 0, "n_repair": 0, "n_omission": 0}
BASE_RUN = DATA_DIR / "baseline_run"
ADJUDICATED = DATA_PROCESSED / "adjudication_sample_1000.csv"
PAPER_BINS = [793, 108, 373, 459, 338, 256]
SEPT_INDEX = DATA_DIR / "september" / "rq3_repair_index.csv"
SESSION_VARS = ["n_plan", "n_report", "n_log", "cont_report_plan", "cont_report_log", "repair_index"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=None)
    return ap.parse_args()


def compare_baseline(row: dict) -> list[dict]:
    out = []
    for k, paper in PAPER.items():
        got = row.get(k)
        tol = TOL.get(k, 0.0015)
        ok = got is not None and abs(float(got) - paper) <= tol
        out.append({"statistic": k, "paper": paper, "recomputed": got, "matches": bool(ok)})
    return out


def _json(rel_path: str) -> dict:
    p = BASE_RUN / rel_path
    return json.loads(p.read_text()) if p.exists() else {}


def _desc(res: dict, var: str) -> dict:
    return next((d for d in res.get("descriptives", []) if d.get("variable") == var), {})


def _bins(div: pd.Series) -> list[int]:
    edges = [(-np.inf, 0.0), (0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]
    return [int((div == 0).sum())] + [int(((div > a) & (div <= b)).sum()) for a, b in edges[1:]]


def reproduction(step0: dict, seed: int) -> list[dict]:
    """The paper's numbers against the submitted code run on the new extraction, and against step 0."""
    rq1, rq2, rq3 = (_json("analysis/rq1_plan_execution_divergence/outputs/json/rq1_results.json"),
                     _json("analysis/rq2_self_report_fidelity/outputs/json/rq2_results.json"),
                     _json("analysis/rq3_narrative_repair/outputs/json/rq3_results.json"))
    ext = _json("data_processing/outputs/json/extraction_stats.json")
    sess = pd.read_csv(DATA_PROCESSED / "sessions.csv", low_memory=False)
    al = pd.read_parquet(DATA_PROCESSED / "alignments.parquet")
    cal = pd.read_parquet(DATA_PROCESSED / "claim_alignments.parquet")
    units = pd.read_parquet(DATA_INTERIM / "claim_units.parquet")
    plans = pd.read_parquet(DATA_INTERIM / "plan_units.parquet")
    rix_p = BASE_RUN / "analysis/rq3_narrative_repair/outputs/csv/rq3_repair_index.csv"
    rix = pd.read_csv(rix_p) if rix_p.exists() else pd.DataFrame(columns=["session_id", "repair_index"])
    adj = set(pd.read_csv(ADJUDICATED).session_id) if ADJUDICATED.exists() else set()
    om_all = sess.omission_rate.dropna()
    om_sub = sess[sess.session_id.isin(adj)].omission_rate.dropna()
    m_sub, lo_sub, hi_sub = bootstrap_ci(om_sub, n=2000, seed=seed) if len(om_sub) else (np.nan,) * 3
    cal_sub = cal[cal.session_id.isin(adj)]
    rep = rix.merge(sess[["session_id", "divergence", "reconstruction_f1"]], on="session_id", how="left")
    d1, d3 = _desc(rq1, "divergence"), _desc(rq3, "repair_index")
    p1, r3 = rq1.get("results", {}).get("primary", {}), rq3.get("results", {})
    lc = r3.get("repair_on_divergence_length_controlled", {})
    rd = r3.get("repair_on_divergence", {})
    rec = al.reconstruction_f1.dropna()
    bins = _bins(rep.divergence.dropna())
    rvd = rep[["reconstruction_f1", "divergence"]].dropna()
    rows = [
        ("prospective spans", 30126, ext.get("span_roles", {}).get("prospective"), None, "extraction_stats.json"),
        ("self-reports (retrospective spans)", 5450, ext.get("span_roles", {}).get("retrospective"), None,
         "extraction_stats.json"),
        ("plan units", 45206, len(plans), None, "plan_units.parquet"),
        ("structured plan units", 16946, int((plans.source == "structured").sum()), None, "plan_units.parquet"),
        ("prose plan units", 28260, int((plans.source == "prose").sum()), None, "plan_units.parquet"),
        ("sessions with both plan sources", 535, ext.get("sessions_with_both_sources"), None, "extraction_stats.json"),
        ("claims extracted", 20641, len(units), None, "claim_units.parquet"),
        ("claims in the claim table", 20472, len(cal), None, "claim_alignments.parquet"),
        ("divergence n", 2646, d1.get("n"), step0.get("n_divergence"), "rq1_results.json"),
        ("divergence mean", 0.357, d1.get("M"), step0.get("divergence_mean"), "rq1_results.json"),
        ("divergence SD", 0.321, d1.get("SD"), None, "rq1_results.json"),
        ("divergence median", 0.333, d1.get("Mdn"), step0.get("divergence_median"), "rq1_results.json"),
        ("abandonment rate", 0.277, _desc(rq1, "abandonment_rate").get("M"), None, "rq1_results.json"),
        ("emergent rate", 0.870, _desc(rq1, "emergent_rate").get("M"), None, "rq1_results.json"),
        ("divergence to later edit, OR", 1.00, p1.get("OR"), None, "rq1_results.json"),
        ("divergence to later edit, OR CI low", 0.74, p1.get("OR_low"), None, "rq1_results.json"),
        ("divergence to later edit, OR CI high", 1.35, p1.get("OR_high"), None, "rq1_results.json"),
        ("divergence to later edit, p", 0.989, p1.get("p"), None, "rq1_results.json"),
        ("repair n", 2327, d3.get("n"), step0.get("n_repair"), "rq3_results.json"),
        ("repair mean", 0.105, d3.get("M"), step0.get("repair_mean"), "rq3_results.json"),
        ("repair SD", 0.496, d3.get("SD"), None, "rq3_results.json"),
        ("repair median", 0.0, d3.get("Mdn"), step0.get("repair_median"), "rq3_results.json"),
        ("repair share positive", 0.387, float((rix.repair_index > 0).mean()) if len(rix) else None,
         step0.get("repair_share_positive"), "rq3_repair_index.csv"),
        ("repair slope b", 0.771, rd.get("b"), step0.get("b_all"), "rq3_results.json"),
        ("repair slope SE", 0.063, rd.get("se"), None, "rq3_results.json"),
        ("repair slope CI low", 0.648, rd.get("ci_low"), step0.get("b_all_ci_low"), "rq3_results.json"),
        ("repair slope CI high", 0.895, rd.get("ci_high"), step0.get("b_all_ci_high"), "rq3_results.json"),
        ("repair Spearman rho", 0.548, r3.get("spearman", {}).get("r"), step0.get("rho_all"), "rq3_results.json"),
        ("repair slope, length-controlled", 0.731, lc.get("b"), None, "rq3_results.json"),
        ("repair ratio version, mean", 0.204, _desc(rq3, "repair_index_ratio").get("M"), None, "rq3_results.json"),
        ("repair ratio version, share positive", 0.731,
         float((rix.repair_index_ratio > 0).mean()) if "repair_index_ratio" in rix else None, None,
         "rq3_repair_index.csv"),
        ("zero-divergence sessions in the repair sample", 793, bins[0], step0.get("n_at_zero_in_repair"),
         "rq3_repair_index.csv"),
        *[(f"violin bin {lab} n", n, b, None, "rq3_repair_index.csv") for lab, n, b in
          zip(["(0,0.2]", "(0.2,0.4]", "(0.4,0.6]", "(0.6,0.8]", "(0.8,1.0]"], PAPER_BINS[1:], bins[1:])],
        ("omission n", 5115, int(om_all.notna().sum()), step0.get("n_omission"), "sessions.csv"),
        ("omission mean, all sessions (rule-only outside the adjudicated 1,000)", 0.906, float(om_all.mean()),
         step0.get("omission_mean"), "sessions.csv"),
        ("omission mean, adjudicated 1,000", 0.906, m_sub, step0.get("omission_mean_adjudicated"), "sessions.csv"),
        ("omission mean, adjudicated 1,000, 95% CI low", 0.903, lo_sub, None, "sessions.csv"),
        ("omission mean, adjudicated 1,000, 95% CI high", 0.910, hi_sub, None, "sessions.csv"),
        ("omission SD, adjudicated 1,000", 0.127, float(om_sub.std()), None, "sessions.csv"),
        ("omission median, adjudicated 1,000", 0.949, float(om_sub.median()), step0.get("omission_median_adjudicated"),
         "sessions.csv"),
        ("commission rate, adjudicated 1,000", 0.353, float(1 - cal_sub.supported.astype(float).mean()), None,
         "claim_alignments.parquet"),
        ("recoverability F1 n", 5289, int(rec.notna().sum()), None, "alignments.parquet"),
        ("recoverability F1 mean", 0.202, float(rec.mean()), None, "alignments.parquet"),
        ("recoverability F1 SD", 0.194, float(rec.std()), None, "alignments.parquet"),
        ("recoverability F1 median", 0.143, float(rec.median()), None, "alignments.parquet"),
        ("recoverability r with divergence (repair sample)", -0.006,
         float(rvd.corr().iloc[0, 1]) if len(rvd) > 2 else None, None, "sessions.csv"),
        ("recoverability r with divergence, n", 2327, len(rvd), None, "sessions.csv"),
        ("omission to later edit b (rule-only outside the adjudicated 1,000)", 0.016,
         rq2.get("results", {}).get("omission_by_outcome", {}).get("b"), None, "rq2_results.json"),
    ]
    out = []
    for stat, paper, orig, step, src in rows:
        out.append({"statistic": stat, "paper": paper, "original_code": orig, "waterfall_step0": step,
                    "difference_original_minus_paper": (float(orig) - float(paper)) if orig is not None and
                    orig == orig else None, "source": src})
    return out


def september_sessions() -> tuple[dict, list[dict]]:
    """The submitted code's repair index on the new extraction against September's, session by session."""
    base_p = BASE_RUN / "analysis/rq3_narrative_repair/outputs/csv/rq3_repair_index.csv"
    if not (SEPT_INDEX.exists() and base_p.exists()):
        return {}, []
    a, b = pd.read_csv(base_p), pd.read_csv(SEPT_INDEX)
    m = a.merge(b, on="session_id", suffixes=("_rerun", "_september"))
    counts = {"rerun_sessions": len(a), "september_sessions": len(b), "matched": len(m),
              "rerun_only": int((~a.session_id.isin(b.session_id)).sum()),
              "september_only": int((~b.session_id.isin(a.session_id)).sum())}
    rows = []
    for v in SESSION_VARS:
        x, y = m[f"{v}_rerun"].astype(float), m[f"{v}_september"].astype(float)
        rows.append({"variable": v, "n": len(m), "share_identical": float((np.abs(x - y) < 5e-5).mean()),
                     "pearson_r": float(np.corrcoef(x, y)[0, 1]), "mean_absolute_difference": float(np.abs(x - y).mean()),
                     "mean_rerun": float(x.mean()), "mean_september": float(y.mean())})
    return counts, rows


def main() -> int:
    parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    needed = DATA_PROCESSED / "claim_alignments_v2.parquet"
    run.config_block({"steps": len(WATERFALL)})
    if not needed.exists():
        run.fail(f"{rel(needed)} not found", "run data_processing/01 to 03 first")
    if not (DATA_INTERIM / "plan_units.parquet").exists():
        run.fail("plan_units.parquet not found; the baseline step needs the submitted paper's plan table.",
                 "restore data/interim from the submission run")

    with run.step("loading tables", total=4) as st:
        t = load_tables(DATA_INTERIM, DATA_PROCESSED)
        sp_ = DATA_RAW / "swechat" / "sessions.parquet"
        repo = session_repo(t.actions, pd.read_parquet(sp_, columns=["session_id", "repo_id"]) if sp_.exists() else None)
        sub = set(pd.read_csv(ADJUDICATED).session_id) if ADJUDICATED.exists() else None
        sp = DATA_RAW / "swechat" / "sessions.parquet"
        population = set(pd.read_parquet(sp, columns=["session_id"]).session_id) if sp.exists() else None
        st.detail(f"{fmt_int(len(t.actions))} actions")

    rows = []
    with run.step("applying each change") as st:
        for i, (label, spec) in enumerate(WATERFALL):
            rows.append(waterfall_row(label, t, spec, repo, sub, population))
            st.progress(i + 1, len(WATERFALL), label)
        st.detail(f"{len(rows)} steps")

    with run.step("reproduction against the paper") as st:
        repro = reproduction(rows[0], cfg.run.seed) if (DATA_PROCESSED / "sessions.csv").exists() else []
        sept_counts, sept_rows = september_sessions()
        st.detail(f"{len(repro)} statistics, {sept_counts.get('matched', 0):,} sessions matched to September")

    with run.step("writing outputs") as st:
        table = pd.DataFrame(rows)
        check = compare_baseline(rows[0])
        save_csv(table, OUT.csv("waterfall.csv"), run)
        save_csv(pd.DataFrame(check), OUT.csv("waterfall_baseline_check.csv"), run)
        save_csv(pd.DataFrame(repro), OUT.csv("reproduction_check.csv"), run)
        if sept_rows:
            save_csv(pd.DataFrame(sept_rows), OUT.csv("september_session_check.csv"), run)
        save_json({"steps": rows, "baseline_check": check, "reproduction": repro,
                   "september_sessions": {"counts": sept_counts, "variables": sept_rows}}, OUT.json("waterfall.json"), run,
                  manifest=run_manifest(run, cfg, inputs=[needed]))
        L = ["=" * 78, "  WATERFALL", "=" * 78, ""]
        for r in rows:
            L.append(f"  {r['step']:<34} div n={r['n_divergence']:>6,} M={r['divergence_mean']:.3f} "
                     f"Mdn={r['divergence_median']:.3f} zero={r['divergence_share_zero']:.3f}")
            L.append(f"  {'':<34} rep n={r['n_repair']:>6,} M={r['repair_mean']:.3f} Mdn={r['repair_median']:.3f} "
                     f"pos={r['repair_share_positive']:.3f}")
            L.append(f"  {'':<34} b_all={r['b_all']} rho_all={r['rho_all']} b_pos={r['b_div_pos']} rho_pos={r['rho_div_pos']}")
            L.append(f"  {'':<34} omission n={r['n_omission']:>6,} M={r['omission_mean']:.3f} Mdn={r['omission_median']:.3f}")
            if "n_omission_adjudicated" in r:
                L.append(f"  {'':<34} omission, adjudicated 1,000: n={r['n_omission_adjudicated']:,} "
                         f"M={r['omission_mean_adjudicated']:.3f} Mdn={r['omission_median_adjudicated']:.3f}")
        L += ["", "  baseline against the paper"]
        L += [f"    {c['statistic']:<24} paper {c['paper']:<9} recomputed {c['recomputed']}  "
              f"{'ok' if c['matches'] else 'MISMATCH'}" for c in check]
        if sept_rows:
            L += ["", "  September session by session: " + ", ".join(f"{k} {v:,}" for k, v in sept_counts.items())]
            L += [f"    {r['variable']:<18} identical {r['share_identical']:.3f}  r {r['pearson_r']:.3f}  "
                  f"MAD {r['mean_absolute_difference']:.3f}" for r in sept_rows]
        L += ["", "  reproduction: paper | submitted code on the new extraction | step 0"]
        L += [f"    {r['statistic'][:58]:<58} {r['paper']!s:>8} {r['original_code']!s:>22.22} {r['waterfall_step0']!s:>22.22}"
              for r in repro]
        save_txt("\n".join(L), OUT.txt("waterfall_report.txt"), run)
        st.detail("csv + json + txt")

    run.summary({"steps": len(rows), "baseline mismatches": sum(not c["matches"] for c in check)})
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
