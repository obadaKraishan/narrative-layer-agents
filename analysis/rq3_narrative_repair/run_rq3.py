#!/usr/bin/env python
"""Narrative repair: the repair index and its relation to divergence."""

from __future__ import annotations

import argparse
import pathlib
import sys
from difflib import SequenceMatcher

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.apa_report import APAReport, EffectSize                    # noqa: E402
from src.config import load_config                                  # noqa: E402
from src.io_utils import run_manifest, save_csv, save_json          # noqa: E402
from src.logging_utils import fmt_int, start_run                    # noqa: E402
from src.paths import DATA_INTERIM, Outputs, SESSIONS_CSV, rel      # noqa: E402
from src.plotting import binned_relationship, hist, repair_by_bin, save, style  # noqa: E402
from src.stats_utils import (                                       # noqa: E402
    bootstrap_ci, coef_table, describe, icc, mediation, ols_clustered, spearman,
)

OUT = Outputs(__file__)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sessions", default=str(SESSIONS_CSV))
    ap.add_argument("--claims", default=str(DATA_INTERIM.parent / "processed" / "claims.csv"))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-mediation", action="store_true",
                    help="skip the bootstrap mediation (the slow step)")
    return ap.parse_args()


def _seq_sim(a: list[str], b: list[str]) -> float:
    """SequenceMatcher ratio: 2M / (len(a) + len(b))."""
    if not a or not b:
        return float("nan")
    return SequenceMatcher(a=a, b=b, autojunk=False).ratio()


def _containment(report: list[str], other: list[str]) -> float:
    """Share of the REPORT's elements matched in `other`.

    This is the length-robust measure, and it is the one the paper should
    lead with. SequenceMatcher.ratio() divides by the summed length of both
    sequences, so comparing a 4-claim report against a 6-step plan and
    against a 59-action log is not a fair contest: the ratio against the log
    is capped near 2*4/63 = .13 before any content is considered, while
    against the plan it can reach .8. A repair index built on ratio() would
    partly measure "reports are short like plans", which is an artefact.

    Containment fixes the denominator at len(report) for both comparisons,
    so the two similarities are directly comparable.
    """
    if not report or not other:
        return float("nan")
    m = sum(bl.size for bl in
            SequenceMatcher(a=report, b=other, autojunk=False).get_matching_blocks())
    return m / len(report)


def build_repair_index(run) -> pd.DataFrame:
    """similarity(report, plan) - similarity(report, log), per session.

    The report's implied action sequence comes from the claims' inferred
    action types, which 03 already stored per claim.
    """
    plans_p = DATA_INTERIM / "plan_units.parquet"
    actions_p = DATA_INTERIM / "actions.parquet"
    claims_p = DATA_INTERIM.parent / "processed" / "claim_alignments.parquet"
    for p in (plans_p, actions_p, claims_p):
        if not p.exists():
            run.fail(f"{rel(p)} not found", "run data_processing/01 to 03 first")

    import re
    CUES = [(r"\b(read|look|inspect|check|review|open|examine|find|search|grep)\b", "read"),
            (r"\b(write|create|add|edit|update|modify|change|fix|refactor|delete)\b", "write"),
            (r"\b(run|execute|test|build|install|compile|pytest|npm|make)\b", "execute"),
            (r"\b(fetch|download|request|curl|browse)\b", "network"),
            (r"\b(plan|track|todo|task)\b", "orchestrate")]

    def to_type(s: str) -> str:
        s = (s or "").lower()
        for pat, k in CUES:
            if re.search(pat, s):
                return k
        return "other"

    plans = pd.read_parquet(plans_p)
    plans["type"] = plans.text.map(to_type)
    pl = (plans.sort_values(["session_id", "turn_number", "unit_index"])
          .groupby("session_id").type.apply(list))

    acts = pd.read_parquet(actions_p)
    ac = (acts.sort_values(["session_id", "action_index"])
          .groupby("session_id").action_type.apply(list))

    cl = pd.read_parquet(claims_p)
    col = "claim_action_type" if "claim_action_type" in cl else "text"
    if col == "text":
        cl["claim_action_type"] = cl.text.map(to_type)
    rp = cl.groupby("session_id").claim_action_type.apply(list)

    rows = []
    for sid in set(pl.index) & set(ac.index) & set(rp.index):
        c_plan = _containment(rp[sid], pl[sid])
        c_log = _containment(rp[sid], ac[sid])
        s_plan = _seq_sim(rp[sid], pl[sid])
        s_log = _seq_sim(rp[sid], ac[sid])
        if np.isnan(c_plan) or np.isnan(c_log):
            continue
        rows.append({"session_id": sid,
                     # primary: length-robust
                     "cont_report_plan": round(c_plan, 4),
                     "cont_report_log": round(c_log, 4),
                     "repair_index": round(c_plan - c_log, 4),
                     # secondary: ratio-based, for the robustness check
                     "sim_report_plan": round(s_plan, 4),
                     "sim_report_log": round(s_log, 4),
                     "repair_index_ratio": round(s_plan - s_log, 4),
                     "n_report": len(rp[sid]), "n_plan": len(pl[sid]),
                     "n_log": len(ac[sid])})
    return pd.DataFrame(rows)


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    seed = args.seed or cfg.run.seed
    sp = pathlib.Path(args.sessions)

    run.config_block({"sessions": rel(sp), "seed": seed,
                      "mediation": "off" if args.no_mediation else
                                   f"on ({cfg.stats.bootstrap_resamples:,} resamples)"})
    if not sp.exists():
        run.fail(f"{rel(sp)} not found", "python data_processing/04_build_analysis_dataset.py")

    with run.step("building the repair index", total=6) as st:
        repair = build_repair_index(run)
        st.detail(f"{fmt_int(len(repair))} sessions")
    if not len(repair):
        run.fail("Repair index empty.", "Check that 02 and 03 produced plans and claims.")

    with run.step("joining") as st:
        sess = pd.read_csv(sp).merge(repair, on="session_id", how="left")
        d = sess[sess.repair_index.notna()].copy()
        st.detail(f"{fmt_int(len(d))} sessions with a repair index")

    rep = APAReport("Narrative repair", rq="rq3", cfg=cfg,
                    manifest=run_manifest(run, cfg, inputs=[sp]))

    with run.step("descriptives") as st:
        cols = [c for c in ("repair_index", "cont_report_plan", "cont_report_log",
                            "repair_index_ratio", "sim_report_plan", "sim_report_log",
                            "reconstruction_f1", "divergence", "omission_rate")
                if c in d]
        desc = [{"variable": c, **describe(d[c])} for c in cols]
        m, lo, hi = bootstrap_ci(d.repair_index, n=2000, seed=seed)
        share_pos = float((d.repair_index > 0).mean())
        rep.sample(n_started=len(sess), n_sessions=len(d),
                   n_repositories=int(d.repo_id.nunique()),
                   exclusions=[("no plan, log and report together",
                                len(sess) - len(d),
                                "repair index needs all three sequences")])
        rep.descriptives(
            desc,
            prose=(f"The repair index was positive in {100*share_pos:.1f}% of sessions "
                   f"(M = {m:.3f}, 95% CI [{lo:.3f}, {hi:.3f}]). A positive value means "
                   f"the self-report resembles the plan the agent stated more than it "
                   f"resembles the actions the agent took. Values near zero mean the "
                   f"report tracks execution; negative values mean it tracks execution "
                   f"more closely than it tracks the plan."))
        st.detail(f"{len(desc)} measures")

    fits, results = [], {}
    with run.step("models") as st:
        i = icc(d, "repair_index", "repo_id")
        rep.assumption("Clustering (ICC by repository)", f"ICC = {i:.3f}", passed=True,
                       action="Standard errors clustered on repository.")
        if "divergence" in d and d.divergence.notna().sum() > 30:
            f1 = ols_clustered("repair_index ~ divergence", d.dropna(subset=["divergence"]),
                               "repo_id", "repair ~ divergence")
            fits.append(f1)
            t = f1.term("divergence")
            verb = ("significantly predicted" if t["p"] < cfg.stats.alpha
                    else "did not significantly predict")
            rep.result(f"Plan-execution divergence {verb} narrative repair",
                       test="OLS, SEs clustered on repository",
                       # b is the effect size, so it is not repeated in stats
                       stats={"SE": t["se"], "t": t["z"]}, p=t["p"],
                       effect=EffectSize("b", t["b"], (t["ci_low"], t["ci_high"])),
                       n=f1.n,
                       note=("This is the connective claim: if divergence predicts "
                             "repair, the self-report is where situated action gets "
                             "narrated back into a plan."))
            results["repair_on_divergence"] = t

            r, p, n, rci = spearman(d.divergence, d.repair_index)
            rep.result("Divergence and repair covaried",
                       test="Spearman rank correlation",
                       stats={"n": n}, p=p,
                       effect=EffectSize("r", r, rci))
            results["spearman"] = {"r": r, "p": p, "n": n, "ci": rci}

        if "reconstruction_f1" in d and d.reconstruction_f1.notna().sum() > 30:
            f2 = ols_clustered("reconstruction_f1 ~ divergence + omission_rate",
                               d.dropna(subset=["reconstruction_f1", "divergence",
                                                "omission_rate"]),
                               "repo_id", "recoverability")
            fits.append(f2)
            st.detail(f"{len(fits)} models (probe present)")
        else:
            run.warn("reconstruction_f1 absent: run 03 without --no-probe to add "
                     "the recoverability DV. RQ3 rests on the repair index alone "
                     "until then.")
            st.detail(f"{len(fits)} models (no probe)")

    with run.step("mediation") as st:
        med = None
        if (not args.no_mediation and "reconstruction_f1" in d
                and d.reconstruction_f1.notna().sum() > 30):
            med = mediation(d, "divergence", "omission_rate", "reconstruction_f1",
                            cluster="repo_id", n_boot=cfg.stats.bootstrap_resamples,
                            seed=seed)
            if "error" not in med:
                rep.result(
                    "Fidelity mediated the path from divergence to recoverability",
                    test=f"Bootstrap mediation ({med['n_boot']:,} cluster resamples)",
                    stats={"a": med["a"], "b": med["b"], "c_prime": med["c_prime"]},
                    p=None,
                    effect=EffectSize("indirect", med["indirect"], med["indirect_ci"]))
                results["mediation"] = med
            st.detail("fitted" if med and "error" not in med else "not fitted")
        else:
            st.detail("skipped (needs the reconstruction probe)")

    with run.step("robustness: measure definition and length") as st:
        checks = []
        if "repair_index_ratio" in d:
            r_agree, p_agree, n_agree, ci_agree = spearman(d.repair_index,
                                                           d.repair_index_ratio)
            pos_c = float((d.repair_index > 0).mean())
            pos_r = float((d.repair_index_ratio > 0).mean())
            agree = (r_agree > 0.5) and (abs(pos_c - pos_r) < 0.25)
            checks.append({
                "check": "ratio-based repair index",
                "result": f"positive in {100*pos_r:.1f}% (containment: {100*pos_c:.1f}%), "
                          f"rank correlation r = {r_agree:.2f}",
                "conclusion_holds": agree,
                "note": ("the two definitions agree" if agree else
                         f"the definitions rank sessions similarly (r = {r_agree:.2f}) "
                         f"but disagree on how many sessions show repair "
                         f"({100*pos_r:.0f}% vs {100*pos_c:.0f}%); containment is "
                         f"primary because the ratio version is length-biased")})
        if {"n_report", "n_log", "n_plan"} <= set(d.columns):
            f_len = ols_clustered(
                "repair_index ~ divergence + n_report + n_plan + n_log",
                d.dropna(subset=["divergence"]), "repo_id", "repair ~ divergence + lengths")
            fits.append(f_len)
            tl = f_len.term("divergence")
            base = results.get("repair_on_divergence", {})
            shrink = (abs(tl["b"]) / abs(base.get("b", tl["b"]))
                      if base.get("b") else float("nan"))
            checks.append({
                "check": "controlling for sequence lengths",
                "result": f"b = {tl['b']:.3f}, 95% CI [{tl['ci_low']:.3f}, "
                          f"{tl['ci_high']:.3f}], p = {tl['p']:.4f}",
                "conclusion_holds": tl["p"] < cfg.stats.alpha and tl["b"] > 0,
                "note": (f"retains {100*shrink:.0f}% of the uncontrolled coefficient"
                         if np.isfinite(shrink) else "")})
            results["repair_on_divergence_length_controlled"] = tl
        if checks:
            rep.robustness(checks, prose=(
                "The repair index is a difference of two similarities, so the way "
                "similarity is defined matters. Containment fixes the denominator at "
                "the length of the report for both comparisons; the ratio definition "
                "does not, and is therefore partly a function of how much shorter a "
                "report is than an action log. Both are reported, and the models "
                "additionally control for the three sequence lengths."))
        st.detail(f"{len(checks)} checks")

    with run.step("figures and outputs") as st:
        style(cfg)
        figs = []
        f, alt = hist(d.repair_index, "Narrative repair index", "Repair index")
        save(f, OUT.figure("rq3_repair_distribution"), cfg, run)
        figs.append({"number": "1", "caption": "Distribution of the narrative repair index.",
                     "alt": alt})
        if "divergence" in d:
            f, alt = repair_by_bin(d, "divergence", "repair_index",
                                   "Plan-execution divergence", "Repair index", cfg=cfg)
            save(f, OUT.figure("rq3_repair_by_divergence"), cfg, run)
            figs.append({"number": "2",
                         "caption": "Repair index against plan-execution divergence. "
                                    "Points are sessions; the line gives binned means "
                                    "with 95\\% intervals. The dotted line marks zero, "
                                    "where a report is equally close to the plan and to "
                                    "the log.", "alt": alt})
        if "reconstruction_f1" in d and d.reconstruction_f1.notna().any():
            f, alt = binned_relationship(d, "divergence", "reconstruction_f1",
                                         "Divergence", "Reconstruction $F_1$",
                                         cfg=cfg, ref=None)
            save(f, OUT.figure("rq3_reconstruction_by_divergence"), cfg, run)
            figs.append({"number": "3", "caption": "Reconstruction F1 against divergence.",
                         "alt": alt})

        rep.method_paragraph(
            "Narrative repair was operationalised as the difference between two sequence "
            "similarities: between the self-report's implied action sequence and the "
            "agent's stated plan, and between that same report and the executed action "
            "log. A positive index means the report resembles the plan more than it "
            "resembles execution. Both sequences were expressed in canonical action "
            "types so the three are comparable. Similarity is CONTAINMENT: the share "
            "of the report's elements matched in the comparison sequence, which fixes "
            "the denominator at the report's length so the two comparisons are fair "
            "despite action logs being an order of magnitude longer than plans. A "
            "ratio-based definition is reported as a robustness check. We regressed "
            "the repair index on plan-execution divergence with standard errors "
            "clustered on repository, controlling for the lengths of all three sequences"
            + (", and fitted a bootstrap mediation from divergence through omission to "
               "reconstruction F1." if results.get("mediation") else "."))
        rep.captions(figures=figs)

        save_csv(pd.DataFrame(desc), OUT.csv("rq3_descriptives.csv"), run)
        save_csv(repair, OUT.csv("rq3_repair_index.csv"), run)
        if fits:
            save_csv(pd.DataFrame([r for f in fits for r in coef_table(f)]),
                     OUT.csv("rq3_path_model.csv"), run)
        save_json({"n_sessions": len(d), "descriptives": desc, "icc": i,
                   "share_positive": share_pos, "results": results,
                   "mediation": med,
                   "models": [{"name": f.name, "aic": f.aic, "n": f.n} for f in fits]},
                  OUT.json("rq3_results.json"), run,
                  manifest=run_manifest(run, cfg, inputs=[sp]))
        rep.save(OUT.txt("rq3_apa_report.txt"), run)
        st.detail(f"{len(figs)} figures")

    problems = rep.validate()
    for p in problems[:5]:
        run.warn(p)
    run.summary({
        "sessions": len(d),
        "mean repair index": f"{d.repair_index.mean():.3f}",
        "positive repair": f"{100*share_pos:.1f}%",
        "models fitted": len(fits),
        "report problems": len(problems),
    })
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
