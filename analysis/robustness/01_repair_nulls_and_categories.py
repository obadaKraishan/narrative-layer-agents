#!/usr/bin/env python
"""Permutation nulls for the repair slope, under every category scheme."""

from __future__ import annotations

import argparse
import pathlib
import sys
import time
from dataclasses import replace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import load_config                                  # noqa: E402
from src.io_utils import run_manifest, save_csv, save_json, save_txt  # noqa: E402
from src.logging_utils import fmt_int, start_run                    # noqa: E402
from src.measures import (                                          # noqa: E402
    EXPLORATORY, SCHEMES, Spec, build_sequences, compute, fit_block, load_tables, null_distribution,
    null_summary, session_repo,
)
from src.paths import DATA_INTERIM, DATA_PROCESSED, DATA_RAW, Outputs, rel  # noqa: E402
from src.plotting import null_slopes, save_bundle, style            # noqa: E402

OUT = Outputs(__file__)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=None)
    return ap.parse_args()


def population() -> set | None:
    """Sessions present in the corpus's sessions table, the population every analysis uses."""
    p = DATA_RAW / "swechat" / "sessions.parquet"
    return set(pd.read_parquet(p, columns=["session_id"]).session_id) if p.exists() else None


def describe_scheme(m: pd.DataFrame, repo: pd.Series, pop: set | None = None) -> dict:
    m = m.assign(repo_id=m.session_id.map(repo))
    if pop is not None:
        m = m[m.session_id.isin(pop)]
    d = m[m.divergence.notna()]
    r = m[m.repair.notna() & m.divergence.notna()]
    pos = r[r.divergence > 0]
    a, b = fit_block(r), fit_block(pos)
    return {"n_divergence": len(d), "divergence_mean": float(d.divergence.mean()),
            "divergence_median": float(d.divergence.median()), "divergence_share_zero": float((d.divergence == 0).mean()),
            "n_repair": len(r), "repair_mean": float(r.repair.mean()), "repair_median": float(r.repair.median()),
            "repair_share_positive": float((r.repair > 0).mean()),
            "b_all": a["b"], "b_all_ci_low": a["ci_low"], "b_all_ci_high": a["ci_high"], "rho_all": a["rho"],
            "n_div_pos": b["n"], "b_div_pos": b["b"], "b_div_pos_ci_low": b["ci_low"], "b_div_pos_ci_high": b["ci_high"],
            "rho_div_pos": b["rho"]}


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    seed = args.seed or cfg.run.seed
    needed = DATA_PROCESSED / "claim_alignments_v2.parquet"
    run.config_block({"permutations": args.n_perm, "seed": seed})
    if not needed.exists():
        run.fail(f"{rel(needed)} not found", "run data_processing/01 to 03 first")

    with run.step("loading tables", total=3) as st:
        t = load_tables(DATA_INTERIM, DATA_PROCESSED)
        sp_ = DATA_RAW / "swechat" / "sessions.parquet"
        repo = session_repo(t.actions, pd.read_parquet(sp_, columns=["session_id", "repo_id"]) if sp_.exists() else None)
        pop = population()
        st.detail(f"{fmt_int(len(t.actions))} actions")

    cat_rows, null_rows, primary_draws, runtimes = [], [], {}, []
    variants = ([(s, replace(Spec(), scheme=s), False) for s in SCHEMES]
                + [("shell6_legacy_mapper", replace(Spec(), leftmost_mapper=False), False)]
                + [(s, replace(Spec(), scheme=s), True) for s in EXPLORATORY])
    with run.step("schemes and nulls") as st:
        for offset, (scheme, spec, exploratory) in enumerate(variants):
            s = build_sequences(t, spec)
            m = compute(t, spec, s)
            cat_rows.append({"scheme": scheme, "exploratory": exploratory, **describe_scheme(m, repo, pop)})
            div = m.divergence.to_numpy()
            inpop = m.session_id.isin(pop).to_numpy() if pop is not None else np.ones(len(m), bool)
            for sample, mask in (("divergence above zero", (div > 0) & inpop), ("all", np.isfinite(div) & inpop)):
                for j, kind in enumerate(("N1", "N2")):
                    t0 = time.perf_counter()
                    res = null_distribution(s, div, kind, args.n_perm, seed + offset * 10 + j, mask)
                    null_rows.append({"scheme": scheme, "exploratory": exploratory, "sample": sample,
                                      **null_summary(res)})
                    runtimes.append({"scheme": scheme, "sample": sample, "null": kind,
                                     "seconds": time.perf_counter() - t0})
                    if scheme == "shell6" and sample == "divergence above zero":
                        primary_draws[kind] = res["b_null"]
            st.progress(offset + 1, len(variants), scheme)
        st.detail(f"{len(null_rows)} null comparisons")
    cats, nulls = pd.DataFrame(cat_rows), pd.DataFrame(null_rows)

    with run.step("decision rule and outputs") as st:
        prim = cats[cats.scheme == "shell6"].iloc[0]
        pn = nulls[(nulls.scheme == "shell6") & (nulls["sample"] == "divergence above zero")].set_index("null")
        ci_ok = prim.b_div_pos is not None and prim.b_div_pos > 0 and prim.b_div_pos_ci_low > 0
        beats = {k: bool(prim.b_div_pos > pn.loc[k, "b_null_p95"]) for k in ("N1", "N2")}
        verdict = {"b_obs": prim.b_div_pos, "ci": [prim.b_div_pos_ci_low, prim.b_div_pos_ci_high],
                   "ci_excludes_zero_positive": bool(ci_ok), "exceeds_null_p95": beats,
                   "supported": bool(ci_ok and all(beats.values()))}
        style(cfg)
        fig, data, facts = null_slopes(float(prim.b_div_pos), (prim.b_div_pos_ci_low, prim.b_div_pos_ci_high),
                                       primary_draws, {"N1": "within-report shuffle", "N2": "cross-session swap"}, cfg)
        save_bundle(fig, "fig_repair_slope_vs_nulls", OUT, cfg, run, data, facts)
        save_csv(cats, OUT.csv("category_scheme_results.csv"), run)
        save_csv(nulls, OUT.csv("null_results.csv"), run)
        save_csv(pd.DataFrame(runtimes), OUT.csv("null_runtimes.csv"), run)
        save_json({"decision_rule": verdict, "schemes": cat_rows, "nulls": null_rows},
                  OUT.json("repair_nulls.json"), run, manifest=run_manifest(run, cfg, inputs=[needed]))
        L = ["=" * 78, "  REPAIR SLOPE AGAINST PERMUTATION NULLS", "=" * 78, "",
             f"  decision rule met: {verdict['supported']}",
             f"  observed b (divergence above zero): {prim.b_div_pos:.3f} "
             f"[{prim.b_div_pos_ci_low:.3f}, {prim.b_div_pos_ci_high:.3f}]", ""]
        for r in null_rows:
            tag = " (exploratory)" if r["exploratory"] else ""
            L.append(f"  {r['scheme']:<18}{r['sample']:<24}{r['null']:<4} n={r['n_sessions']:>6,} b={r['b_obs']:+.3f} "
                     f"null mean={r['b_null_mean']:+.3f} p95={r['b_null_p95']:+.3f} p={r['b_perm_p']:.3f}{tag}")
        save_txt("\n".join(L), OUT.txt("repair_nulls_report.txt"), run)
        st.detail("csv + json + txt + figure")

    run.summary({"schemes": len(cats), "null comparisons": len(nulls), "decision rule met": verdict["supported"]})
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
