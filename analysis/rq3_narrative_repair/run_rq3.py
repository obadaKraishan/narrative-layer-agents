#!/usr/bin/env python
"""Narrative repair: the repair index and its relation to divergence."""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.apa_report import APAReport, EffectSize                    # noqa: E402
from src.config import load_config                                  # noqa: E402
from src.io_utils import run_manifest, save_csv, save_json          # noqa: E402
from src.logging_utils import fmt_int, start_run                    # noqa: E402
from src.paths import DATA_PROCESSED, Outputs, rel                  # noqa: E402
from src.plotting import binned_relationship, fixed_bins, hist, repair_by_bin, save, save_bundle, style  # noqa: E402
from src.stats_utils import (                                       # noqa: E402
    bootstrap_ci, coef_table, describe, icc, ols_clustered, spearman,
)

OUT = Outputs(__file__)
SESSIONS_V2 = DATA_PROCESSED / "sessions_v2.csv"
DIV_DEFS = ["div_pooled", "div_time", "div_window", "div_initial"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sessions", default=str(SESSIONS_V2))
    ap.add_argument("--seed", type=int, default=None)
    return ap.parse_args()


def zero_divergence_table(d: pd.DataFrame) -> list[dict]:
    """Share of repair > 0 among sessions at zero divergence, per definition."""
    rows = []
    for c in DIV_DEFS:
        if c not in d:
            continue
        z = d[d[c] == 0]
        rows.append({"definition": c, "n_at_zero": len(z),
                     "share_repair_positive": float((z.repair > 0).mean()) if len(z) else None})
    return rows


def fit_block(d: pd.DataFrame, cfg, label: str, seed: int, rep: APAReport) -> dict:
    f1 = ols_clustered("repair ~ divergence", d, "repo_id", f"repair ~ divergence ({label})")
    t = f1.term("divergence")
    rep.result(f"Repair on divergence, {label} sample",
               test="OLS, SEs clustered on repository",
               stats={"SE": t["se"], "t": t["z"]}, p=t["p"],
               effect=EffectSize("b", t["b"], (t["ci_low"], t["ci_high"])), n=f1.n)
    r, p, n, rci = spearman(d.divergence, d.repair)
    rep.result(f"Rank correlation of divergence and repair, {label} sample",
               test="Spearman rank correlation", stats={"n": n}, p=p, effect=EffectSize("r", r, rci))
    f_len = ols_clustered("repair ~ divergence + n_report + n_plan + n_log", d, "repo_id",
                          f"repair ~ divergence + lengths ({label})")
    tl = f_len.term("divergence")
    return {"fit": f1, "fit_len": f_len, "ols": t, "ols_length_controlled": tl,
            "spearman": {"r": r, "p": p, "n": n, "ci": rci}}


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    seed = args.seed or cfg.run.seed
    sp = pathlib.Path(args.sessions)
    run.config_block({"sessions": rel(sp), "seed": seed})
    if not sp.exists():
        run.fail(f"{rel(sp)} not found", "python data_processing/04_build_analysis_dataset.py")

    with run.step("loading", total=5) as st:
        sess = pd.read_csv(sp)
        d = sess[sess.repair.notna() & sess.divergence.notna()].copy()
        pos = d[d.divergence > 0].copy()
        st.detail(f"{fmt_int(len(d))} sessions with repair, {fmt_int(len(pos))} with divergence above zero")
    if not len(d):
        run.fail("Repair index empty.", "Check that 02 and 03 produced plans and claims.")

    rep = APAReport("Narrative repair", rq="rq3", cfg=cfg, manifest=run_manifest(run, cfg, inputs=[sp]))

    with run.step("descriptives") as st:
        cols = [c for c in ("repair", "cont_report_plan", "cont_report_log", "divergence", "div_pooled",
                            "div_window", "div_initial", "reconstruction_f1", "omission_1to1") if c in d]
        desc = [{"sample": "all", "variable": c, **describe(d[c])} for c in cols]
        desc += [{"sample": "divergence above zero", "variable": c, **describe(pos[c])} for c in cols]
        m, lo, hi = bootstrap_ci(d.repair, n=2000, seed=seed)
        share_pos = float((d.repair > 0).mean())
        rep.sample(n_started=len(sess), n_sessions=len(d), n_repositories=int(d.repo_id.nunique()),
                   exclusions=[("no plan, log and report together", len(sess) - len(d),
                                "repair needs all three sequences")])
        rep.descriptives([{"variable": r["variable"], **{k: v for k, v in r.items() if k not in ("sample", "variable")}}
                          for r in desc if r["sample"] == "all"],
                         prose=(f"Repair was positive in {100*share_pos:.1f}% of sessions "
                                f"(M = {m:.3f}, 95% CI [{lo:.3f}, {hi:.3f}])."))
        zeros = zero_divergence_table(d)
        st.detail(f"{len(desc)} measures")

    results: dict = {}
    fits = []
    with run.step("models") as st:
        i = icc(d, "repair", "repo_id")
        rep.assumption("Clustering (ICC by repository)", f"ICC = {i:.3f}", passed=True,
                       action="Standard errors clustered on repository.")
        for label, frame in (("divergence above zero", pos), ("all", d)):
            if len(frame) > 30 and frame.divergence.std() > 0:
                blk = fit_block(frame, cfg, label, seed, rep)
                fits += [blk.pop("fit"), blk.pop("fit_len")]
                results[label] = blk
        if "reconstruction_f1" in d and d.reconstruction_f1.notna().sum() > 30:
            fits.append(ols_clustered("reconstruction_f1 ~ divergence + omission_1to1",
                                      d.dropna(subset=["reconstruction_f1", "divergence", "omission_1to1"]),
                                      "repo_id", "recoverability"))
        st.detail(f"{len(fits)} models")

    with run.step("figures") as st:
        style(cfg)
        figs = []
        def facts(v: pd.Series, what: str, alt_text: str) -> dict:
            hist_c, edges = np.histogram(v.dropna(), bins=30)
            return {"what": what, "n": int(v.notna().sum()), "mean": float(v.mean()), "median": float(v.median()),
                    "x_range": [float(v.min()), float(v.max())], "bin_edges": edges.tolist(),
                    "bin_counts": hist_c.tolist(), "alt": alt_text}

        f, alt = hist(d.repair, "Narrative repair index", "Repair index")
        save_bundle(f, "fig_repair_distribution", OUT, cfg, run, d[["session_id", "repair"]],
                    facts(d.repair, "repair index", alt))
        figs.append({"number": "1", "caption": "Distribution of the repair index.", "alt": alt})
        div_all = sess[sess.divergence.notna()]
        f, alt = hist(div_all.divergence, "Plan-execution divergence", "Time-aligned divergence")
        save_bundle(f, "fig_divergence_distribution", OUT, cfg, run, div_all[["session_id", "divergence"]],
                    facts(div_all.divergence, "time-aligned divergence", alt))
        figs.append({"number": "2", "caption": "Distribution of time-aligned divergence.", "alt": alt})
        f, alt = repair_by_bin(d, "divergence", "repair", "Plan-execution divergence", "Repair index", cfg=cfg)
        bins = pd.qcut(d.divergence.rank(method="first"), 5, labels=False)
        by_bin = d.assign(bin=bins).groupby("bin").agg(n=("repair", "size"), divergence_min=("divergence", "min"),
                                                       divergence_max=("divergence", "max"), median=("repair", "median"),
                                                       mean=("repair", "mean")).reset_index()
        save_bundle(f, "fig_repair_violins", OUT, cfg, run, d[["session_id", "divergence", "repair"]],
                    {"n": int(len(d)), "bins": by_bin.to_dict("records"), "alt": alt})
        figs.append({"number": "3", "caption": "Repair index across bins of time-aligned divergence.", "alt": alt})
        for col, tag in (("divergence", "time_aligned"), ("div_pooled", "pooled")):
            if col not in d:
                continue
            f, alt = repair_by_bin(d.assign(_x=d[col]), "_x", "repair", f"Divergence ({tag.replace('_', '-')})",
                                   "Repair index", cfg=cfg, fixed=True)
            idx, names = fixed_bins(d[col])
            tab = (d.assign(bin=idx.map(dict(enumerate(names)))).groupby("bin", sort=False)
                   .agg(n=("repair", "size"), median=("repair", "median"), mean=("repair", "mean"),
                        q1=("repair", lambda v: float(np.percentile(v, 25))),
                        q3=("repair", lambda v: float(np.percentile(v, 75)))).reindex(names).reset_index())
            save_bundle(f, f"fig_repair_violins_paper_bins_{tag}", OUT, cfg, run,
                        d[["session_id", col, "repair"]], {"n": int(len(d)), "bins": tab.to_dict("records"), "alt": alt,
                                                           "x": col, "fitted_line": False})
            figs.append({"number": str(len(figs) + 1),
                         "caption": f"Repair index in the submitted figure's divergence bins ({tag.replace('_', '-')} "
                                    "divergence). Dots mark medians and bars the interquartile range; no line is fitted.",
                         "alt": alt})
        if "reconstruction_f1" in d and d.reconstruction_f1.notna().any():
            f, alt = binned_relationship(d, "divergence", "reconstruction_f1", "Divergence", "Reconstruction $F_1$",
                                         cfg=cfg, ref=None)
            save(f, OUT.figure("rq3_reconstruction_by_divergence"), cfg, run)
            figs.append({"number": "4", "caption": "Reconstruction F1 against divergence.", "alt": alt})
        rep.captions(figures=figs)
        st.detail(f"{len(figs)} figures")

    with run.step("writing outputs") as st:
        rep.method_paragraph(
            "Repair is the difference between the report's containment in the plan and its containment "
            "in the log, each the exact longest common subsequence over the report's length. The primary "
            "inferential sample is sessions whose time-aligned divergence is above zero. Standard errors "
            "are clustered on repository.")
        save_csv(pd.DataFrame(desc), OUT.csv("rq3_descriptives_v2.csv"), run)
        save_csv(pd.DataFrame(zeros), OUT.csv("rq3_zero_divergence_v2.csv"), run)
        if fits:
            save_csv(pd.DataFrame([r for f in fits for r in coef_table(f)]), OUT.csv("rq3_models_v2.csv"), run)
        save_json({"n_sessions": len(d), "n_divergence_above_zero": len(pos), "descriptives": desc,
                   "icc": i, "share_positive": share_pos, "zero_divergence": zeros, "results": results,
                   "models": [{"name": f.name, "aic": f.aic, "n": f.n} for f in fits]},
                  OUT.json("rq3_results_v2.json"), run, manifest=run_manifest(run, cfg, inputs=[sp]))
        rep.save(OUT.txt("rq3_apa_report_v2.txt"), run)
        st.detail("csv + json + txt")

    for prob in rep.validate()[:5]:
        run.warn(prob)
    run.summary({"sessions": len(d), "divergence above zero": len(pos), "mean repair": f"{d.repair.mean():.3f}",
                 "positive repair": f"{100*share_pos:.1f}%", "models fitted": len(fits)})
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
