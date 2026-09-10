#!/usr/bin/env python
"""Self-report fidelity: omission, recoverability and the valence contrast."""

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
from src.paths import CLAIMS_CSV, Outputs, SESSIONS_CSV, rel        # noqa: E402
from src.plotting import bar_by, dist_pair, save, session_alignment, style  # noqa: E402
from src.stats_utils import (                                       # noqa: E402
    bootstrap_ci, cliffs_delta, coef_table, describe, holm, icc,
    logit_clustered, ols_clustered, spearman,
)

OUT = Outputs(__file__)
MEASURES = ["omission_rate", "commission_rate", "verifiable_share"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sessions", default=str(SESSIONS_CSV))
    ap.add_argument("--claims", default=str(CLAIMS_CSV))
    ap.add_argument("--outcome", default="human_intervened")
    ap.add_argument("--seed", type=int, default=None)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    seed = args.seed or cfg.run.seed
    sp, cp = pathlib.Path(args.sessions), pathlib.Path(args.claims)

    run.config_block({"sessions": rel(sp), "claims": rel(cp),
                      "outcome": args.outcome, "seed": seed})
    for p in (sp, cp):
        if not p.exists():
            run.fail(f"{rel(p)} not found", "python data_processing/04_build_analysis_dataset.py")

    with run.step("loading", total=6) as st:
        sess = pd.read_csv(sp)
        claims = pd.read_csv(cp)
        scored = sess[sess.omission_rate.notna()].copy()
        st.detail(f"{fmt_int(len(scored))} sessions, {fmt_int(len(claims))} claims")
    if not len(claims):
        run.fail("No claim units.", "Re-run data_processing/02 with a pinned snapshot.")

    rep = APAReport("Retrospective fidelity", rq="rq2", cfg=cfg,
                    manifest=run_manifest(run, cfg, inputs=[sp, cp]))

    with run.step("descriptives") as st:
        desc = [{"variable": m, **describe(scored[m])} for m in MEASURES if m in scored]
        cat = []
        if "claim_type" in claims:
            vc = claims.claim_type.value_counts()
            cat += [{"variable": "claim_type", "level": str(k), "n": int(v),
                     "pct": 100 * v / len(claims)} for k, v in vc.items()]
        if "match_method" in claims:
            vc = claims.match_method.value_counts()
            cat += [{"variable": "match_method", "level": str(k), "n": int(v),
                     "pct": 100 * v / len(claims)} for k, v in vc.head(8).items()]

        om_m, om_lo, om_hi = bootstrap_ci(scored.omission_rate, n=2000, seed=seed)
        rep.sample(n_started=len(sess), n_sessions=len(scored), n_claims=len(claims),
                   n_repositories=int(scored.repo_id.nunique()),
                   exclusions=[("no self-report extracted", len(sess) - len(scored),
                                "no retrospective span, or no claims recovered")])
        rep.descriptives(
            desc, categorical=cat,
            prose=(f"Self-reports referenced {100*(1-om_m):.1f}% of the actions their "
                   f"sessions executed (omission M = {om_m:.3f}, 95% CI "
                   f"[{om_lo:.3f}, {om_hi:.3f}]); that is, roughly one action in "
                   f"{1/max(1-om_m, 1e-9):.0f} appears in the report at all. Of "
                   f"{len(claims):,} claims extracted, "
                   f"{100*claims.supported.mean():.1f}% were supported by a matching "
                   f"action in the log."))
        st.detail(f"{len(desc)} measures, {len(cat)} levels")

    fits, results = [], {}
    with run.step("assumptions and models") as st:
        i = icc(scored, "omission_rate", "repo_id")
        rep.assumption("Clustering (ICC by repository)", f"ICC = {i:.3f}", passed=True,
                       action="Session models cluster SEs on repository; claim models "
                              "cluster on session.")
        if "match_method" in claims:
            llm_share = float(claims.match_method.astype(str).str.startswith("llm_").mean())
            rep.assumption(
                "Share of verdicts decided by the LLM adjudicator",
                f"{100*llm_share:.1f}% of claims",
                passed=llm_share < 0.60,
                action=("Rule-decided and model-decided verdicts are reported "
                        "separately; validation/01 scores the adjudicator against "
                        "the structured gold set."))
        sk = float(scored.omission_rate.skew())
        rep.assumption("Omission distribution", f"skew = {sk:.2f}",
                       passed=abs(sk) < 2,
                       action="Non-parametric contrasts reported alongside the models.")

        d = scored.dropna(subset=[args.outcome]) if args.outcome in scored else pd.DataFrame()
        if len(d) > 30:
            covs = [c for c in ("turn_count", "n_actions_total", "n_claims")
                    if c in d and d[c].notna().any()]
            f_om = ols_clustered(
                "omission_rate ~ " + " + ".join([args.outcome] + covs), d,
                "repo_id", "omission ~ outcome + covariates")
            f_cm = ols_clustered(
                "commission_rate ~ " + " + ".join([args.outcome] + covs),
                d.dropna(subset=["commission_rate"]), "repo_id",
                "commission ~ outcome + covariates")
            fits = [f_om, f_cm]
            st.detail(f"{len(fits)} models, n = {f_om.n:,}")
        else:
            st.detail("no usable outcome column")

    with run.step("valence asymmetry") as st:
        if "verifiable" in claims and args.outcome in claims:
            cl = claims.dropna(subset=["verifiable", args.outcome])
            good = cl[cl[args.outcome] == 0].verifiable.astype(float)
            bad = cl[cl[args.outcome] == 1].verifiable.astype(float)
            if len(good) > 30 and len(bad) > 30:
                dlt, ci = cliffs_delta(bad, good)
                rep.result(
                    "Claims from sessions the human later corrected were less "
                    "verifiable than claims from sessions they did not",
                    test="Claim-level contrast, bootstrap CI",
                    stats={"n1": len(bad), "n2": len(good)}, p=None,
                    effect=EffectSize("Cliff's delta", dlt, ci))
                results["valence_verifiability"] = {"delta": dlt, "ci": ci}
                fit_v = logit_clustered(
                    f"verifiable ~ {args.outcome}", cl.assign(
                        verifiable=cl.verifiable.astype(int)), "session_id",
                    "verifiable ~ outcome")
                fits.append(fit_v)
                t = fit_v.term(args.outcome)
                if t:
                    verb = ("significantly predicted" if t["p"] < cfg.stats.alpha
                            else "did not significantly predict")
                    rep.result(f"Human intervention {verb} claim verifiability",
                               test="Logistic regression, SEs clustered on session",
                               stats={"b": t["b"], "SE": t["se"], "z": t["z"]},
                               p=t["p"],
                               effect=EffectSize("OR", t["OR"], (t["OR_low"], t["OR_high"])),
                               n=fit_v.n)
        if fits and fits[0].term(args.outcome):
            t = fits[0].term(args.outcome)
            verb = ("significantly predicted" if t["p"] < cfg.stats.alpha
                    else "did not significantly predict")
            rep.result(f"Human intervention {verb} omission",
                       test="OLS, SEs clustered on repository",
                       stats={"SE": t["se"], "t": t["z"]}, p=t["p"],
                       effect=EffectSize("b", t["b"], (t["ci_low"], t["ci_high"])),
                       n=fits[0].n)
            results["omission_by_outcome"] = t
        st.detail(f"{len(results)} contrasts")

    with run.step("corrections and comparison") as st:
        if fits:
            rep.model_comparison(
                [{"model": f.name, "AIC": f.aic, "BIC": f.bic, "logLik": f.llf,
                  "df": len(f.coefs), "marginal_R2": f.pseudo_r2,
                  "conditional_R2": None} for f in fits])
            terms = [r for r in coef_table(fits[0]) if r["term"] != "Intercept"]
            adj = holm([r["p"] for r in terms])
            rep.multiple_comparisons(
                f"RQ2 omission model terms ({len(terms)} tests)",
                cfg.stats.multiple_comparison_method,
                [{"test": r["term"], "p_uncorrected": r["p"], "p_corrected": a,
                  "significant_after": a < cfg.stats.alpha} for r, a in zip(terms, adj)])
        st.detail("done")

    with run.step("figures and outputs") as st:
        style(cfg)
        figs = []
        try:
            from src.paths import DATA_INTERIM, DATA_PROCESSED
            acts = pd.read_parquet(DATA_INTERIM / "actions.parquet")
            cal = pd.read_parquet(DATA_PROCESSED / "claim_alignments.parquet")
            plans = pd.read_parquet(DATA_INTERIM / "plan_units.parquet")
            med = scored.omission_rate.median()
            cand = scored.assign(d=(scored.omission_rate - med).abs()).sort_values("d")
            cand = cand[cand.session_id.isin(set(cal.session_id) & set(acts.session_id))]
            if len(cand):
                sid = cand.session_id.iloc[0]
                f, alt = session_alignment(acts, cal, plans, sid, cfg=cfg)
                save(f, OUT.figure("rq2_session_alignment"), cfg, run)
                figs.append({"number": str(len(figs) + 1),
                             "caption": "One session, near the median omission rate, "
                                        "shown as three tracks. Filled squares are "
                                        "actions a claim in the self-report referred "
                                        "to; outlined squares are not referred to.",
                             "alt": alt})
        except Exception as exc:
            run.warn(f"session figure skipped: {exc}")

        div = scored.divergence if "divergence" in scored else scored.omission_rate
        f, alt = dist_pair(scored.omission_rate, div,
                           "Omission rate", "Divergence", cfg=cfg)
        save(f, OUT.figure("rq2_distributions"), cfg, run)
        figs.append({"number": str(len(figs) + 1),
                     "caption": "(a) Share of executed actions no claim in the "
                                "self-report referred to. (b) Plan-execution divergence.",
                     "alt": alt})
        if "match_method" in claims:
            f, alt = bar_by(claims.match_method.value_counts().head(8),
                            "How each claim was decided", "Match method", "Claims")
            save(f, OUT.figure("rq2_match_method"), cfg, run)
            figs.append({"number": str(len(figs) + 1),
                         "caption": "How each claim verdict was reached.", "alt": alt})

        rep.method_paragraph(
            f"Self-report fidelity was decomposed into omission and commission. Claim "
            f"units were extracted from each session's final assistant turn using "
            f"{cfg.llm.extractor_snapshot} and matched to the canonical action log, "
            f"first by lexical match on file paths and commands, and where the rules "
            f"could not place a claim, by model adjudication against the session's "
            f"actual candidate actions. Omission is the share of executed actions no "
            f"claim referenced; commission is the share of claims no action supported. "
            f"Non-action claims invert: a claim of the form 'I did not modify X' counts "
            f"as supported when no action touched X. Session-level models cluster "
            f"standard errors on repository; claim-level models cluster on session.")
        rep.captions(figures=figs)

        save_csv(pd.DataFrame(desc), OUT.csv("rq2_descriptives.csv"), run)
        if fits:
            save_csv(pd.DataFrame([r for f in fits for r in coef_table(f)]),
                     OUT.csv("rq2_model_coefficients.csv"), run)
        save_json({"n_sessions": len(scored), "n_claims": len(claims),
                   "descriptives": desc, "icc": i, "results": results,
                   "supported_rate": float(claims.supported.mean()),
                   "models": [{"name": f.name, "aic": f.aic, "n": f.n} for f in fits]},
                  OUT.json("rq2_results.json"), run,
                  manifest=run_manifest(run, cfg, inputs=[sp, cp]))
        rep.save(OUT.txt("rq2_apa_report.txt"), run)
        st.detail(f"{len(figs)} figures")

    problems = rep.validate()
    for p in problems[:5]:
        run.warn(p)
    run.summary({
        "sessions": len(scored), "claims": len(claims),
        "mean omission": f"{scored.omission_rate.mean():.3f}",
        "claims supported": f"{100*claims.supported.mean():.1f}%",
        "models fitted": len(fits), "report problems": len(problems),
    })
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
