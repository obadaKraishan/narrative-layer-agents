#!/usr/bin/env python
"""Applies each correction in turn, from the paper's definitions to the primary specification."""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402

from src.config import load_config                                  # noqa: E402
from src.io_utils import run_manifest, save_csv, save_json, save_txt  # noqa: E402
from src.logging_utils import fmt_int, start_run                    # noqa: E402
from src.measures import WATERFALL, load_tables, session_repo, waterfall_row  # noqa: E402
from src.paths import DATA_INTERIM, DATA_PROCESSED, Outputs, rel    # noqa: E402

OUT = Outputs(__file__)
PAPER = {"n_divergence": 2646, "divergence_mean": 0.357, "divergence_median": 0.333, "n_repair": 2327,
         "repair_mean": 0.105, "repair_median": 0.0, "repair_share_positive": 0.387, "b_all": 0.771, "rho_all": 0.548,
         "n_omission": 5115, "omission_mean": 0.906, "omission_median": 0.949}
TOL = {"n_divergence": 0, "n_repair": 0, "n_omission": 0}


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

    with run.step("loading tables", total=3) as st:
        t = load_tables(DATA_INTERIM, DATA_PROCESSED)
        repo = session_repo(t.actions)
        st.detail(f"{fmt_int(len(t.actions))} actions")

    rows = []
    with run.step("applying each change") as st:
        for i, (label, spec) in enumerate(WATERFALL):
            rows.append(waterfall_row(label, t, spec, repo))
            st.progress(i + 1, len(WATERFALL), label)
        st.detail(f"{len(rows)} steps")

    with run.step("writing outputs") as st:
        table = pd.DataFrame(rows)
        check = compare_baseline(rows[0])
        save_csv(table, OUT.csv("waterfall.csv"), run)
        save_csv(pd.DataFrame(check), OUT.csv("waterfall_baseline_check.csv"), run)
        save_json({"steps": rows, "baseline_check": check}, OUT.json("waterfall.json"), run,
                  manifest=run_manifest(run, cfg, inputs=[needed]))
        L = ["=" * 78, "  WATERFALL", "=" * 78, ""]
        for r in rows:
            L.append(f"  {r['step']:<34} div n={r['n_divergence']:>6,} M={r['divergence_mean']:.3f} "
                     f"Mdn={r['divergence_median']:.3f} zero={r['divergence_share_zero']:.3f}")
            L.append(f"  {'':<34} rep n={r['n_repair']:>6,} M={r['repair_mean']:.3f} Mdn={r['repair_median']:.3f} "
                     f"pos={r['repair_share_positive']:.3f}")
            L.append(f"  {'':<34} b_all={r['b_all']} rho_all={r['rho_all']} b_pos={r['b_div_pos']} rho_pos={r['rho_div_pos']}")
            L.append(f"  {'':<34} omission n={r['n_omission']:>6,} M={r['omission_mean']:.3f} Mdn={r['omission_median']:.3f}")
        L += ["", "  baseline against the paper"]
        L += [f"    {c['statistic']:<24} paper {c['paper']:<9} recomputed {c['recomputed']}  "
              f"{'ok' if c['matches'] else 'MISMATCH'}" for c in check]
        save_txt("\n".join(L), OUT.txt("waterfall_report.txt"), run)
        st.detail("csv + json + txt")

    run.summary({"steps": len(rows), "baseline mismatches": sum(not c["matches"] for c in check)})
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
