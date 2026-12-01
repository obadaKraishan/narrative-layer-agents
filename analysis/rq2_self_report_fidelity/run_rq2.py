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
from src.action_types import FINE_TO_COARSE                        # noqa: E402
from src.costs import estimate                                    # noqa: E402
from src.coverage import CONSEQUENTIAL                            # noqa: E402
from src.llm_client import LLMClient                              # noqa: E402
from src.paths import DATA_INTERIM, DATA_PROCESSED, Outputs, PROMPTS_DIR, rel  # noqa: E402
from src.plotting import (                                         # noqa: E402
    bar_by, dist_pair, omission_by_type, omission_variants, save, save_bundle, session_alignment, style,
)
from src.stats_utils import (                                       # noqa: E402
    bootstrap_ci, cliffs_delta, coef_table, describe, holm, icc,
    logit_clustered, ols_clustered, spearman, wilson_ci,
)

OUT = Outputs(__file__)
MEASURES = ["omission_1to1", "omission_strict", "omission_lenient", "omission_j1", "commission_rate", "verifiable_share"]
VARIANTS = [("one-to-one, action", "omission_1to1"), ("strict, action", "omission_strict"),
            ("lenient, action", "omission_lenient"), ("J1 model matcher, action", "omission_j1"),
            ("strict, episode", "omission_episode_strict"), ("lenient, episode", "omission_episode_lenient"),
            ("J1 model matcher, episode", "omission_episode_j1"),
            ("strict, directory episode", "omission_episode2_strict"),
            ("lenient, directory episode", "omission_episode2_lenient"),
            ("J1 model matcher, directory episode", "omission_episode2_j1"),
            ("one-to-one, episode", "omission_episode_1to1"),
            ("J1, every claim covers (sensitivity), action", "omission_j1_all_claims"),
            ("J1, every claim covers (sensitivity), episode", "omission_episode_j1_all_claims"),
            ("strict with path segments (sensitivity), action", "omission_strict_ps"),
            ("strict with path segments (sensitivity), episode", "omission_episode_strict_ps")]
MODEL_OUTCOMES = ["omission_1to1", "omission_strict", "omission_lenient", "omission_j1"]
COVER_COLS = {"one_to_one": "covered_1to1", "strict": "covered_strict", "lenient": "covered_lenient",
              "j1": "covered_j1", "strict_ps": "covered_strict_ps"}
OMISSION_MATCHERS = {"j1": "J1", "strict": "strict", "lenient": "lenient"}
SENSITIVITY = ([(f"{tag} omission, action", f"omission_{m}") for m, tag in OMISSION_MATCHERS.items()]
               + [(f"{tag} omission, episode", f"omission_episode_{m}") for m, tag in OMISSION_MATCHERS.items()]
               + [(f"{tag} coverage of the consequential set (session has none covered)", f"{m}_consequential_none")
                  for m, tag in OMISSION_MATCHERS.items()]
               + [("recoverability (probe F1)", "reconstruction_f1"), ("J2 oversight recall", "oversight_recall")])


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sessions", default=str(DATA_PROCESSED / "sessions_v2.csv"))
    ap.add_argument("--claims", default=str(DATA_PROCESSED / "claims_v2.csv"))
    ap.add_argument("--outcome", default="later_human_edit")
    ap.add_argument("--no-probe-rescore", action="store_true",
                    help="skip reading the cached probe outputs")
    ap.add_argument("--dry-run", action="store_true",
                    help="count uncached probe prompts and exit; calls nothing")
    ap.add_argument("--seed", type=int, default=None)
    return ap.parse_args()


def breakdowns(cov: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Action-level uncovered rates by fine type, and session-level any-covered rates."""
    action_rows, session_rows = [], []
    cover = {k: v for k, v in COVER_COLS.items() if v in cov}
    fine_sets = [(k, [k]) for k in FINE_TO_COARSE] + [("consequential", list(CONSEQUENTIAL))]
    for label, types in fine_sets:
        mask = cov.fine_type.isin(types)
        if label == "consequential" and "irreversible" in cov:
            mask |= cov.irreversible.astype(bool)
        sub = cov[mask]
        if not len(sub):
            continue
        for name, col in cover.items():
            action_rows.append({"fine_type": label, "matcher": name, "n_actions": len(sub),
                                "p_uncovered": float(1 - sub[col].mean())})
            none = sub.groupby("session_id")[col].any().eq(False)
            session_rows.append({"fine_type": label, "matcher": name, "n_sessions": int(len(none)),
                                 "p_no_action_covered": float(none.mean())})
    for label, flag in (("irreversible", "irreversible"), ("irreversible (command position)", "irreversible_tight")):
        if flag not in cov:
            continue
        irr = cov[cov[flag].astype(bool)]
        if not len(irr):
            continue
        for name, col in cover.items():
            action_rows.append({"fine_type": label, "matcher": name, "n_actions": len(irr),
                                "p_uncovered": float(1 - irr[col].mean())})
            none = irr.groupby("session_id")[col].any().eq(False)
            session_rows.append({"fine_type": label, "matcher": name, "n_sessions": int(len(none)),
                                 "p_no_action_covered": float(none.mean())})
    return pd.DataFrame(action_rows), pd.DataFrame(session_rows)


def _mean_ci(v: pd.Series, seed: int) -> tuple[float, float, float, int]:
    v = v.dropna().astype(float)
    if not len(v):
        return np.nan, np.nan, np.nan, 0
    m, lo, hi = bootstrap_ci(v, n=2000, seed=seed)
    return m, lo, hi, len(v)


def _share_ci(v: pd.Series) -> tuple[float, float, float, int]:
    v = v.dropna().astype(bool)
    lo, hi = wilson_ci(int(v.sum()), len(v))
    return (float(v.mean()) if len(v) else np.nan), lo, hi, len(v)


def length_tercile_ci(scored: pd.DataFrame, seed: int, matchers=tuple(OMISSION_MATCHERS)) -> pd.DataFrame:
    """The five length-tercile measures with 95% intervals: bootstrap for means, Wilson for shares.

    The command-position irreversible check is a sixth row, the sensitivity for the fixed pattern. The two omission
    measures are given for every matcher, the primary first; the paper shows the primary's.
    """
    rows = []
    for level, g in scored.groupby("length_tercile", observed=True):
        measures = [("file-mention recall", _mean_ci(g.file_mention_recall, seed)),
                    ("testing mentioned given a test run", _share_ci(g.loc[g.has_test_run.astype(bool), "mentions_testing"])),
                    ("irreversible mentioned given one", _share_ci(g.loc[g.has_irreversible.astype(bool), "mentions_irreversible"]))]
        if "has_irreversible_tight" in g:
            measures.append(("irreversible (command position) mentioned given one",
                             _share_ci(g.loc[g.has_irreversible_tight.fillna(False).astype(bool),
                                             "mentions_irreversible_tight"])))
        for m in matchers:
            if f"omission_{m}" in g:
                measures.append((f"action omission ({m})", _mean_ci(g[f"omission_{m}"], seed)))
            if f"{m}_consequential_none" in g:
                measures.append((f"consequential none covered ({m})", _share_ci(g[f"{m}_consequential_none"])))
        rows += [{"length_tercile": str(level), "measure": name, "estimate": m, "ci_low": lo, "ci_high": hi, "n": n}
                 for name, (m, lo, hi, n) in measures]
    return pd.DataFrame(rows)


def followed_sensitivity(scored: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Each main measure with and without the sessions whose self-report is followed by more tool calls."""
    if "report_followed_by_tool_call" not in scored:
        return pd.DataFrame()
    keep = ~scored.report_followed_by_tool_call.astype(bool)
    rows = []
    for label, col in SENSITIVITY:
        if col not in scored:
            continue
        for sample, frame in (("all sessions", scored), ("without sessions whose report is followed by tool calls",
                                                         scored[keep])):
            m, lo, hi, n = (_share_ci(frame[col]) if col.endswith("_consequential_none") else _mean_ci(frame[col], seed))
            rows.append({"measure": label, "column": col, "sample": sample, "estimate": m, "ci_low": lo, "ci_high": hi,
                         "n": n})
    return pd.DataFrame(rows).assign(n_excluded=int((~keep).sum()))


def _load_prompt(name: str) -> tuple[str, str]:
    text = (PROMPTS_DIR / name).read_text()
    head, _, tail = text.partition("\nUSER\n")
    return head.replace("SYSTEM\n", "", 1).strip(), tail.strip()


def _f1(pred: list, true: list) -> tuple[float, float, float]:
    a, b = pd.Series(pred, dtype=object).value_counts(), pd.Series(true, dtype=object).value_counts()
    tp = float(sum(min(a.get(k, 0), n) for k, n in b.items()))
    prec, rec = tp / max(len(pred), 1), tp / max(len(true), 1)
    return prec, rec, (2 * prec * rec / (prec + rec) if prec + rec else 0.0)


def rescore_probe(cfg, run, args, st) -> tuple[pd.DataFrame, dict]:
    """Rescore the cached probe outputs. Uncached prompts are never called."""
    acts_p, spans_p = DATA_INTERIM / "actions_v2.parquet", DATA_INTERIM / "narrative_spans_v2.parquet"
    if not (acts_p.exists() and spans_p.exists()):
        return pd.DataFrame(), {"error": "v2 interim tables missing"}
    acts = pd.read_parquet(acts_p).sort_values(["session_id", "action_index"])
    spans = pd.read_parquet(spans_p)
    retro = spans[(spans.span_role == "retrospective") & (spans.content.fillna("").str.len() >= 20)]
    truth = {s: g for s, g in acts.groupby("session_id", sort=False)}
    usable = [r for _, r in retro.iterrows() if r.session_id in truth]
    system, tpl = _load_prompt("reconstruction_probe.txt")
    items = [(system, tpl.replace("{REPORT}", (r.content or "")[:6000])) for r in usable]
    client = LLMClient(cfg.llm.probe_snapshot, cfg)
    hit, miss = client.cache_status(items)
    est = estimate(items, hit, miss, client.snapshot, cfg, output_tokens_per_call=200)
    run.note(f"probe: {hit:,} cached, {len(miss):,} uncached, {est.usd:.4f} USD if called (never called here)")
    if args.dry_run:
        return pd.DataFrame(), {"dry_run": est.as_dict()}
    rows = []
    for r, res in zip(usable, client.map(items, cache_only=True)):
        got = None if res.error else res.json()
        if not isinstance(got, list):
            continue
        g = truth[r.session_id]
        pred_type = [str(x.get("action_type", "other")) for x in got if isinstance(x, dict)]
        pred_tgt = {str(x.get("target")).rsplit("/", 1)[-1].lower() for x in got
                    if isinstance(x, dict) and x.get("target")}
        files = {b for b, f in zip(g.action_basename, g.fine_type) if isinstance(b, str) and str(f).startswith("write.")}
        cmds = {c for c in g.command.dropna().astype(str)}
        _, _, f_orig = _f1(pred_type, g.action_type.astype(str).tolist())
        _, _, f_shell = _f1(pred_type, g.coarse_shell.astype(str).tolist())
        p_pairs = {(str(x.get("action_type", "other")), str(x.get("target")).rsplit("/", 1)[-1].lower())
                   for x in got if isinstance(x, dict) and x.get("target")}
        t_pairs = {(c, b) for c, b in zip(g.coarse_shell, g.action_basename) if isinstance(b, str)}
        rows.append({"session_id": r.session_id, "f1_original_types": f_orig, "f1_shell_types": f_shell,
                     "n_files_written": len(files),
                     "file_recall": len(files & pred_tgt) / len(files) if files else np.nan,
                     "n_commands": len(cmds),
                     "command_recall": (sum(any(t and t in c.lower() for t in pred_tgt) for c in cmds) / len(cmds)
                                        if cmds else np.nan),
                     "type_target_precision": len(p_pairs & t_pairs) / len(p_pairs) if p_pairs else np.nan,
                     "type_target_recall": len(p_pairs & t_pairs) / len(t_pairs) if t_pairs else np.nan})
    df = pd.DataFrame(rows)
    return df, {"n": len(df), **{k: float(df[k].mean()) for k in df.columns if k != "session_id"},
                "cache": est.as_dict(), "cache_misses_skipped": len(miss)}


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
        sess = pd.read_csv(sp, low_memory=False)
        claims = pd.read_csv(cp, low_memory=False)
        for extra in ("j1_sessions", "j2_answers"):
            ep = DATA_PROCESSED / f"{extra}.parquet"
            if ep.exists():
                e = pd.read_parquet(ep)
                keep = [c for c in e if c == "session_id" or c.startswith(("omission", "oversight", "j2_file"))]
                sess = sess.merge(e[keep], on="session_id", how="left")
        scored = sess[sess.omission_1to1.notna()].copy()
        st.detail(f"{fmt_int(len(scored))} sessions, {fmt_int(len(claims))} claims")
    if not len(claims):
        run.fail("No claim units.", "Re-run data_processing/02 with a pinned snapshot.")

    if args.dry_run:
        with run.step("dry run: probe cache count") as st:
            _, info = rescore_probe(cfg, run, args, st)
        save_json(info, OUT.json("rq2_dry_run.json"), run, manifest=run_manifest(run, cfg))
        run.done()
        return 0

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

        om_m, om_lo, om_hi = bootstrap_ci(scored.omission_1to1, n=2000, seed=seed)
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
        i = icc(scored, "omission_1to1", "repo_id")
        icc_by_matcher = {m: icc(scored, f"omission_{m}", "repo_id")
                          for m in ("1to1", *OMISSION_MATCHERS) if f"omission_{m}" in scored}
        rep.assumption("Clustering (ICC by repository), primary matcher",
                       f"ICC = {icc_by_matcher.get(cfg.matching.primary, float('nan')):.3f} ({cfg.matching.primary})",
                       passed=True, action="As above.")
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
        sk = float(scored.omission_1to1.skew())
        rep.assumption("Omission distribution", f"skew = {sk:.2f}",
                       passed=abs(sk) < 2,
                       action="Non-parametric contrasts reported alongside the models.")

        d = scored.dropna(subset=[args.outcome]) if args.outcome in scored else pd.DataFrame()
        variant_fits = []
        if len(d) > 30:
            covs = [c for c in ("turn_count", "n_actions_total", "n_claims")
                    if c in d and d[c].notna().any()]
            f_om = ols_clustered(
                "omission_1to1 ~ " + " + ".join([args.outcome] + covs), d,
                "repo_id", "omission ~ outcome + covariates")
            for y in MODEL_OUTCOMES:
                if y in d and d[y].notna().sum() > 30:
                    fy = ols_clustered(f"{y} ~ " + " + ".join([args.outcome] + covs), d.dropna(subset=[y]),
                                       "repo_id", f"{y} ~ outcome + covariates")
                    variant_fits.append({"outcome_measure": y, "n": fy.n, **fy.term(args.outcome)})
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
                    "Verifiability of claims in sessions with and without a later human edit",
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
                    rep.result(f"A later human edit {verb} claim verifiability",
                               test="Logistic regression, SEs clustered on session",
                               stats={"b": t["b"], "SE": t["se"], "z": t["z"]},
                               p=t["p"],
                               effect=EffectSize("OR", t["OR"], (t["OR_low"], t["OR_high"])),
                               n=fit_v.n)
        if fits and fits[0].term(args.outcome):
            t = fits[0].term(args.outcome)
            verb = ("significantly predicted" if t["p"] < cfg.stats.alpha
                    else "did not significantly predict")
            rep.result(f"A later human edit {verb} omission",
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

    with run.step("coverage variants, floor and breakdowns") as st:
        rows = []
        for label, col in VARIANTS:
            if col in scored:
                m_, lo_, hi_ = bootstrap_ci(scored[col], n=2000, seed=seed)
                rows.append({"variant": label, "column": col, "n": int(scored[col].notna().sum()), "mean": m_,
                             "ci_low": lo_, "ci_high": hi_, "sd": float(scored[col].std()),
                             "median": float(scored[col].median())})
        variants = pd.DataFrame(rows)
        floor_stats = {"share_at_floor": float(scored.omission_at_floor.astype(float).mean()),
                       "mean_floor": float(scored.omission_floor.mean()),
                       "mean_excess": float(scored.omission_excess.mean()),
                       "median_excess": float(scored.omission_excess.median()),
                       "zero_claim_reports": int(scored.zero_claim_report.astype(bool).sum())}
        cov = pd.read_parquet(DATA_PROCESSED / "coverage_v2.parquet")
        cov = cov[cov.session_id.isin(set(scored.session_id))]
        j1c = DATA_PROCESSED / "j1_coverage.parquet"
        if j1c.exists():
            cov = cov.merge(pd.read_parquet(j1c)[["session_id", "action_index", "covered_j1"]],
                            on=["session_id", "action_index"], how="left")
        by_fine, by_session = breakdowns(cov)
        scored["length_tercile"] = pd.qcut(scored.n_actions.rank(method="first"), 3,
                                           labels=["short", "medium", "long"])
        terc = (scored.groupby("length_tercile", observed=True)[[c for _, c in VARIANTS if c in scored]]
                .mean().reset_index())
        def check_row(frame: pd.DataFrame) -> dict:
            test = frame.has_test_run.astype(bool)
            irr = frame.has_irreversible.astype(bool)
            tight = frame.has_irreversible_tight.astype(bool) if "has_irreversible_tight" in frame else irr
            return {"n": len(frame), "file_mention_recall_mean": float(frame.file_mention_recall.mean()),
                    "share_mentioning_tests_given_test_run": float(frame.loc[test, "mentions_testing"].astype(float).mean()),
                    "share_mentioning_irreversible_given_irreversible":
                        float(frame.loc[irr, "mentions_irreversible"].astype(float).mean()),
                    "share_mentioning_irreversible_given_irreversible_tight":
                        float(frame.loc[tight, "mentions_irreversible"].astype(float).mean())}

        tercile_of = scored.set_index("session_id").length_tercile
        cov_t = cov.assign(length_tercile=cov.session_id.map(tercile_of)).dropna(subset=["length_tercile"])
        fine_rows, sess_rows, check_rows = [], [], []
        for level, g in cov_t.groupby("length_tercile", observed=True):
            a_, b_ = breakdowns(g)
            fine_rows.append(a_.assign(length_tercile=level))
            sess_rows.append(b_.assign(length_tercile=level))
            check_rows.append({"length_tercile": level, **check_row(scored[scored.length_tercile == level])})
        by_fine_terc = pd.concat(fine_rows, ignore_index=True) if fine_rows else pd.DataFrame()
        by_session_terc = pd.concat(sess_rows, ignore_index=True) if sess_rows else pd.DataFrame()
        checks_terc = pd.DataFrame(check_rows)
        fm = _mean_ci(scored.file_mention_recall, seed)
        tests = _share_ci(scored.loc[scored.has_test_run.astype(bool), "mentions_testing"])
        irr = _share_ci(scored.loc[scored.has_irreversible.astype(bool), "mentions_irreversible"])
        checks = {"file_mention_recall_mean": fm[0], "file_mention_recall_ci": [fm[1], fm[2]],
                  "n_sessions_with_files_written": fm[3],
                  "share_mentioning_tests_given_test_run": tests[0], "share_mentioning_tests_ci": [tests[1], tests[2]],
                  "n_sessions_with_test_run": tests[3],
                  "share_mentioning_irreversible_given_irreversible": irr[0],
                  "share_mentioning_irreversible_ci": [irr[1], irr[2]], "n_sessions_with_irreversible": irr[3]}
        if "has_irreversible_tight" in scored:
            tight = scored.has_irreversible_tight.fillna(False).astype(bool)
            it = _share_ci(scored.loc[tight, "mentions_irreversible_tight"])
            checks["share_mentioning_irreversible_given_irreversible_tight"] = it[0]
            checks["share_mentioning_irreversible_tight_ci"] = [it[1], it[2]]
            checks["n_sessions_with_irreversible_tight"] = it[3]
        cons_mask = cov.fine_type.isin(CONSEQUENTIAL)
        if "irreversible" in cov:
            cons_mask |= cov.irreversible.astype(bool)
        cons = cov[cons_mask]
        for m in OMISSION_MATCHERS:
            if COVER_COLS[m] in cons:
                none = cons.groupby("session_id")[COVER_COLS[m]].any().eq(False)
                scored[f"{m}_consequential_none"] = scored.session_id.map(none).astype(float)
        primary = cfg.matching.primary
        length_ci = length_tercile_ci(scored, seed, (primary, *cfg.matching.others))
        sensitivity = followed_sensitivity(scored, seed)
        st.detail(f"{len(variants)} variants")

    with run.step("recoverability rescoring (cached probe outputs)") as st:
        rescored, recov = pd.DataFrame(), {}
        if not args.no_probe_rescore:
            rescored, recov = rescore_probe(cfg, run, args, st)
        if len(rescored):
            in_om = rescored[rescored.session_id.isin(set(scored.session_id))]
            recov["omission_sample"] = {"n_rescored": int(len(rescored)), "n_in_omission_sample": int(len(in_om)),
                                        "n_outside_sessions_table": int((~rescored.session_id.isin(set(sess.session_id))).sum()),
                                        "n_omission_sessions_without_probe": int(len(set(scored.session_id) - set(rescored.session_id)))}
            for col in ("f1_shell_types", "f1_original_types"):
                v = in_om[col].dropna()
                m_, lo_, hi_ = bootstrap_ci(v, n=cfg.stats.bootstrap_resamples, seed=seed)
                recov["omission_sample"][col] = {"n": int(len(v)), "mean": m_, "ci": [lo_, hi_], "sd": float(v.std()),
                                                 "median": float(v.median())}
        if "reconstruction_f1" in scored and args.outcome in scored and scored.reconstruction_f1.notna().sum() > 30:
            covs = [c for c in ("turn_count", "n_actions_total", "n_claims") if c in scored and scored[c].notna().any()]
            f_rec = ols_clustered("reconstruction_f1 ~ " + " + ".join([args.outcome] + covs),
                                  scored.dropna(subset=["reconstruction_f1", args.outcome]), "repo_id",
                                  "recoverability ~ outcome + covariates")
            fits.append(f_rec)
            results["recoverability_by_outcome"] = f_rec.term(args.outcome)
        if "oversight_recall" in scored and args.outcome in scored and scored.oversight_recall.notna().sum() > 30:
            covs = [c for c in ("turn_count", "n_actions_total", "n_claims") if c in scored and scored[c].notna().any()]
            f_ov = ols_clustered("oversight_recall ~ " + " + ".join([args.outcome] + covs),
                                 scored.dropna(subset=["oversight_recall", args.outcome]), "repo_id",
                                 "oversight recall (J2) ~ outcome + covariates")
            fits.append(f_ov)
            results["oversight_recall_by_outcome"] = f_ov.term(args.outcome)
            results["oversight_recall"] = {"n": int(scored.oversight_recall.notna().sum()),
                                           "mean": float(scored.oversight_recall.mean()),
                                           "median": float(scored.oversight_recall.median())}
        st.detail(f"{len(rescored)} sessions rescored")

    with run.step("figures and outputs") as st:
        style(cfg)
        figs = []
        try:
            acts = pd.read_parquet(DATA_INTERIM / "actions_v2.parquet")
            cal = pd.read_parquet(DATA_PROCESSED / "claim_alignments_v2.parquet")
            plans = pd.read_parquet(DATA_INTERIM / "plan_units_v2.parquet")
            med = scored.omission_1to1.median()
            cand = scored.assign(d=(scored.omission_1to1 - med).abs()).sort_values("d")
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

        fig_v, data_v, facts_v = omission_variants(variants, cfg)
        save_bundle(fig_v, "fig_omission_by_matching_variant", OUT, cfg, run, data_v, facts_v)
        fig_t, data_t, facts_t = omission_by_type(by_fine, by_session, cfg)
        save_bundle(fig_t, "fig_omission_by_fine_type", OUT, cfg, run, data_t, facts_t)
        div = scored.divergence if "divergence" in scored else scored.omission_1to1
        f, alt = dist_pair(scored.omission_1to1, div,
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
            "Omission was computed one-to-many under two rule bounds, at action and episode level, with the "
            "corrected one-to-one matcher for comparison. Non-action claims cover nothing. Session-level models "
            "cluster standard errors on repository; claim-level models cluster on session.")
        rep.captions(figures=figs)

        save_csv(pd.DataFrame(desc), OUT.csv("rq2_descriptives_v2.csv"), run)
        save_csv(variants, OUT.csv("rq2_omission_variants.csv"), run)
        save_csv(pd.DataFrame(variant_fits), OUT.csv("rq2_omission_by_later_edit_variants.csv"), run)
        save_csv(by_fine, OUT.csv("rq2_omission_by_fine_type.csv"), run)
        save_csv(by_session, OUT.csv("rq2_session_level_type_omission.csv"), run)
        save_csv(terc, OUT.csv("rq2_omission_by_length_tercile.csv"), run)
        save_csv(by_fine_terc, OUT.csv("rq2_fine_type_by_length_tercile.csv"), run)
        save_csv(by_session_terc, OUT.csv("rq2_session_type_by_length_tercile.csv"), run)
        save_csv(checks_terc, OUT.csv("rq2_report_checks_by_length_tercile.csv"), run)
        save_csv(length_ci, OUT.csv("rq2_length_tercile_ci.csv"), run)
        save_csv(sensitivity, OUT.csv("rq2_sensitivity_followed_reports.csv"), run)
        if len(rescored):
            save_csv(rescored, OUT.csv("rq2_recoverability_rescored.csv"), run)
        if fits:
            save_csv(pd.DataFrame([r for f in fits for r in coef_table(f)]),
                     OUT.csv("rq2_model_coefficients_v2.csv"), run)
        with_claim = scored.n_claims.fillna(0) > 0
        sample_desc = {"omission_sample": {
            "n_sessions": len(scored), "median_actions_per_session": float(scored.n_actions_total.median()),
            "median_claims_per_report": float(scored.n_claims.fillna(0).median()),
            "n_reports_with_a_claim": int(with_claim.sum()),
            "median_claims_per_report_with_a_claim": float(scored.n_claims[with_claim].median()),
            "mean_claims_per_report_with_a_claim": float(scored.n_claims[with_claim].mean())}}
        save_json({"n_sessions": len(scored), "n_claims": len(claims), "floor": floor_stats,
                   "sample_descriptives": sample_desc,
                   "omission_by_later_edit_variants": variant_fits,
                   "report_checks": checks, "recoverability": recov,
                   "descriptives": desc, "icc": i, "icc_by_matcher": icc_by_matcher,
                   "primary_matcher": cfg.matching.primary, "results": results,
                   "supported_rate": float(claims.supported.mean()),
                   "models": [{"name": f.name, "aic": f.aic, "n": f.n} for f in fits]},
                  OUT.json("rq2_results_v2.json"), run,
                  manifest=run_manifest(run, cfg, inputs=[sp, cp]))
        rep.save(OUT.txt("rq2_apa_report_v2.txt"), run)
        st.detail(f"{len(figs)} figures")

    problems = rep.validate()
    for p in problems[:5]:
        run.warn(p)
    run.summary({
        "sessions": len(scored), "claims": len(claims),
        "mean omission": f"{scored.omission_1to1.mean():.3f}",
        "claims supported": f"{100*claims.supported.mean():.1f}%",
        "models fitted": len(fits), "report problems": len(problems),
    })
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
