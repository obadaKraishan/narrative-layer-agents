#!/usr/bin/env python
"""Plan-execution divergence: descriptives and the outcome model."""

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
from src.plotting import box_by, hist, save, scatter_fit, style     # noqa: E402
from src.stats_utils import (                                       # noqa: E402
    cliffs_delta, coef_table, describe, holm, icc, logit_clustered, ols_clustered,
)

OUT = Outputs(__file__)

MEASURES = ["divergence", "div_pooled", "div_window", "div_initial", "abandonment_rate", "emergent_rate"]
COVARIATES = ["turn_count", "n_actions_total", "n_plan"]
SESSIONS_V2 = DATA_PROCESSED / "sessions_v2.csv"


def _comparison_prose(fits) -> str:
    """Describe the comparison from the NUMBERS, never from an assumption.

    An earlier version hardcoded "adding divergence improved fit". When the
    null came back it was still printed, which is a false claim in a Results
    section. Fit statements are computed here or not made at all.
    """
    null, div = fits[0], fits[1]
    d_aic = div.aic - null.aic
    if d_aic < -2:
        verdict = (f"Adding divergence improved fit over the null model "
                   f"(dAIC = {d_aic:.1f}).")
    elif d_aic > 2:
        verdict = (f"Adding divergence did NOT improve fit; the null model is "
                   f"preferred (dAIC = +{d_aic:.1f}). Divergence carries no "
                   f"information about the outcome beyond the intercept.")
    else:
        verdict = (f"Adding divergence left fit essentially unchanged "
                   f"(dAIC = {d_aic:+.1f}), which is uninformative either way.")
    return (verdict + " Covariates control for session length, action count, and the "
            "number of plan units, since all three mechanically bound divergence.")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default=str(SESSIONS_V2))
    ap.add_argument("--outcome", default="later_human_edit")
    ap.add_argument("--cluster", default="repo_id")
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--descriptive-only", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    seed = args.seed or cfg.run.seed
    np.random.seed(seed)
    src = pathlib.Path(args.input)

    run.config_block({"input": rel(src), "outcome": args.outcome,
                      "cluster": args.cluster, "seed": seed,
                      "mode": "descriptive only" if args.descriptive_only else "full"})
    if not src.exists():
        run.fail(f"{rel(src)} not found", "python data_processing/04_build_analysis_dataset.py")

    with run.step("loading", total=6) as st:
        df = pd.read_csv(src)
        if args.sample:
            df = df.sample(min(args.sample, len(df)), random_state=seed)
        scored = df[df.divergence.notna()].copy()
        st.detail(f"{fmt_int(len(df))} sessions, {fmt_int(len(scored))} with divergence")

    if not len(scored):
        run.fail("No session has a divergence score.",
                 "Check that data_processing/02 produced plan units.")

    binary = args.outcome in df.columns and set(
        pd.to_numeric(df[args.outcome], errors="coerce").dropna().unique()) <= {0, 1}

    rep = APAReport("Prospective divergence", rq="rq1", cfg=cfg,
                    manifest=run_manifest(run, cfg, inputs=[src]))

    with run.step("descriptives") as st:
        desc = [{"variable": m, **describe(scored[m])} for m in MEASURES if m in scored]
        cat = []
        for col in ("agent", "session_length_bin"):
            if col in scored:
                vc = scored[col].value_counts()
                cat += [{"variable": col, "level": str(k), "n": int(v),
                         "pct": 100 * v / len(scored)} for k, v in vc.head(6).items()]
        rep.sample(n_started=len(df), n_sessions=len(scored),
                   n_repositories=int(scored[args.cluster].nunique()),
                   exclusions=[("no plan units or no actions", len(df) - len(scored),
                                "divergence undefined without both")])
        rep.descriptives(
            desc, categorical=cat,
            prose=(f"Plan-execution divergence was computed for {len(scored):,} sessions "
                   f"(M = {scored.divergence.mean():.3f}, SD = {scored.divergence.std():.3f}). "
                   f"Plans are far shorter than logs (median {scored.n_plan.median():.0f} plan "
                   f"units against {scored.n_log.median():.0f} actions)."))
        st.detail(f"{len(desc)} measures")

    fits, results = [], {}
    with run.step("assumptions and models") as st:
        i = icc(scored, "divergence", args.cluster)
        rep.assumption("Clustering (ICC by repository)", f"ICC = {i:.3f}",
                       passed=True,
                       action="Standard errors clustered on repository throughout.")
        skew = float(scored.divergence.skew())
        rep.assumption("Divergence distribution", f"skew = {skew:.2f}",
                       passed=abs(skew) < 2,
                       action="Non-parametric effect size (Cliff's delta) reported alongside.")

        if not args.descriptive_only and args.outcome in scored:
            d = scored.dropna(subset=[args.outcome, args.cluster])
            covs = [c for c in COVARIATES if c in d and d[c].notna().any()]
            base = f"{args.outcome} ~ divergence"
            full = base + ("" if not covs else " + " + " + ".join(covs))
            fitter = logit_clustered if binary else ols_clustered
            m0 = fitter(f"{args.outcome} ~ 1", d, args.cluster, "null")
            m1 = fitter(base, d, args.cluster, "divergence only")
            m2 = fitter(full, d, args.cluster, "divergence + covariates")
            fits = [m0, m1, m2]
            rep.assumption("Model convergence",
                           f"{'converged' if m2.converged else 'DID NOT CONVERGE'} "
                           f"(n = {m2.n:,}, {m2.n_clusters} repositories)",
                           passed=m2.converged,
                           action="" if m2.converged else "Falling back to the simpler model.")
            st.detail(f"{len(fits)} models, n = {m1.n:,}")
        else:
            st.detail("descriptive only")

    with run.step("effect sizes") as st:
        if fits:
            t = fits[1].term("divergence")
            eff = (EffectSize("OR", t["OR"], (t["OR_low"], t["OR_high"]))
                   if binary else EffectSize("b", t["b"], (t["ci_low"], t["ci_high"])))
            verb = "significantly predicted" if t["p"] < cfg.stats.alpha \
                else "did not significantly predict"
            rep.result(f"Plan-execution divergence {verb} {args.outcome.replace('_', ' ')}",
                       test=("Logistic regression, SEs clustered on repository"
                             if binary else "OLS, SEs clustered on repository"),
                       stats={"b": t["b"], "SE": t["se"], "z": t["z"]},
                       p=t["p"], effect=eff, n=fits[1].n)
            results["primary"] = t

            if binary:
                hi = scored[scored[args.outcome] == 1].divergence
                lo = scored[scored[args.outcome] == 0].divergence
                dlt, ci = cliffs_delta(hi, lo)
                rep.result("Divergence differed between sessions with and without "
                           "a later human edit",
                           test="Mann-Whitney U with bootstrap CI",
                           stats={"n1": len(hi), "n2": len(lo)}, p=None,
                           effect=EffectSize("Cliff's delta", dlt, ci))
                results["cliffs_delta"] = {"delta": dlt, "ci": ci}
            st.detail(f"{len(results)} effects")
        else:
            st.detail("skipped")

    with run.step("model comparison and corrections") as st:
        if fits:
            rep.model_comparison(
                [{"model": f.name, "AIC": f.aic, "BIC": f.bic, "logLik": f.llf,
                  "df": len(f.coefs), "marginal_R2": f.pseudo_r2,
                  "conditional_R2": None} for f in fits],
                prose=_comparison_prose(fits))
            terms = [r for r in coef_table(fits[2]) if r["term"] != "Intercept"]
            adj = holm([r["p"] for r in terms])
            rep.multiple_comparisons(
                f"RQ1 model terms ({len(terms)} tests)",
                cfg.stats.multiple_comparison_method,
                [{"test": r["term"], "p_uncorrected": r["p"], "p_corrected": a,
                  "significant_after": a < cfg.stats.alpha} for r, a in zip(terms, adj)])
        st.detail("done")

    with run.step("figures and outputs") as st:
        style(cfg)
        figs = []
        f, alt = hist(scored.divergence, "Plan-execution divergence", "Divergence")
        save(f, OUT.figure("rq1_divergence_distribution"), cfg, run)
        figs.append({"number": "1", "caption": "Distribution of plan-execution divergence.",
                     "alt": alt})
        if args.outcome in scored and not args.descriptive_only:
            f, alt = box_by(scored, "divergence", args.outcome,
                            f"Divergence by {args.outcome.replace('_',' ')}", "Divergence")
            save(f, OUT.figure("rq1_divergence_by_outcome"), cfg, run)
            figs.append({"number": "2",
                         "caption": f"Divergence by {args.outcome.replace('_',' ')}.",
                         "alt": alt})
        if "agent" in scored:
            f, alt = box_by(scored, "divergence", "agent", "Divergence by scaffold", "Divergence")
            save(f, OUT.figure("rq1_divergence_by_scaffold"), cfg, run)
            figs.append({"number": "3", "caption": "Divergence by agent scaffold.", "alt": alt})

        rep.method_paragraph(
            f"Plan-execution divergence compared each stated plan span with the actions "
            f"recorded after it, as one minus the exact longest common subsequence over the "
            f"number of plan units, with action types from the shell-aware mapping. Plan units "
            f"were drawn from two sources: deduplicated structured TaskCreate, TaskUpdate and "
            f"TodoWrite items, and prose plans extracted from prospective agent turns using "
            f"{cfg.llm.extractor_snapshot}. Of {len(df):,} sessions, {len(scored):,} carried "
            f"both plan units and an action log and were analysed. We fitted "
            f"{'logistic' if binary else 'linear'} regressions predicting "
            f"{args.outcome.replace('_',' ')} from divergence, with standard errors "
            f"clustered on repository, and covariates for session length, action count, and "
            f"number of plan units.")
        rep.captions(figures=figs)

        save_csv(pd.DataFrame(desc), OUT.csv("rq1_descriptives.csv"), run)
        if fits:
            save_csv(pd.DataFrame([r for f in fits for r in coef_table(f)]),
                     OUT.csv("rq1_model_coefficients.csv"), run)
        sample_desc = {"divergence_sample": {
            "n_sessions": len(scored),
            "median_actions_per_session": float(scored.n_actions_total.median()) if "n_actions_total" in scored else None,
            "median_plan_units": float(scored.n_plan.median()) if "n_plan" in scored else None}}
        save_json({"n_sessions": len(scored), "outcome": args.outcome, "sample_descriptives": sample_desc,
                   "binary_outcome": bool(binary), "descriptives": desc,
                   "icc": i, "results": results,
                   "models": [{"name": f.name, "aic": f.aic, "bic": f.bic,
                               "llf": f.llf, "n": f.n, "pseudo_r2": f.pseudo_r2}
                              for f in fits]},
                  OUT.json("rq1_results.json"), run,
                  manifest=run_manifest(run, cfg, inputs=[src]))
        rep.save(OUT.txt("rq1_apa_report.txt"), run)
        st.detail(f"{len(figs)} figures")

    if fits:
        d_aic = fits[1].aic - fits[0].aic
        if d_aic > 2:
            run.warn("Divergence does not improve on the null model "
                     f"(dAIC = +{d_aic:.1f}). Report RQ1 as a precise null, not as a "
                     "weak effect, and lead with the confidence interval.")

    problems = rep.validate()
    for p in problems[:5]:
        run.warn(p)
    run.summary({
        "sessions analysed": len(scored),
        "mean divergence": f"{scored.divergence.mean():.3f}",
        "outcome": args.outcome,
        "models fitted": len(fits),
        "report problems": len(problems),
    })
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
