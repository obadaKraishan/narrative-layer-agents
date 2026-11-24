#!/usr/bin/env python
"""Scores plan extraction and claim adjudication against hand coding."""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.action_types import text_type                             # noqa: E402
from src.apa_report import APAReport, EffectSize                    # noqa: E402
from src.config import load_config                                  # noqa: E402
from src.io_utils import run_manifest, save_csv, save_json          # noqa: E402
from src.logging_utils import fmt_int, start_run                    # noqa: E402
from src.paths import DATA_DIR, DATA_INTERIM, DATA_PROCESSED, Outputs, rel  # noqa: E402
from src.plotting import save, style                                # noqa: E402
from src.stats_utils import kappa_ci, kappa_from_labels, stratified_weighted_agreement  # noqa: E402

OUT = Outputs(__file__)
SHEET = OUT.csv("adjudication_coding_sheet.csv")
REPORTED_MATRIX = [[29, 7], [37, 26]]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--score-sheet", action="store_true",
                    help="score the original coding sheet with the corrected kappa interval")
    ap.add_argument("--september", action="store_true",
                    help="score the September coding sheet: verdict mix, reweighting, D3 split, recurrence")
    ap.add_argument("--kappa-check", action="store_true",
                    help="only recompute kappa from the matrix reported in the paper; reads no data")
    ap.add_argument("--seed", type=int, default=None)
    return ap.parse_args()


def score_plan_extraction(run, seed: int) -> dict:
    p = DATA_INTERIM / "plan_units_v2.parquet"
    if not p.exists():
        p = DATA_INTERIM / "plan_units.parquet"
    if not p.exists():
        run.fail(f"{rel(p)} not found", "run data_processing/02 first")
    plans = pd.read_parquet(p)
    if "source" not in plans:
        return {"error": "plan_units has no source column"}

    by = plans.groupby("source").session_id.apply(set)
    if "structured" not in by or "prose" not in by:
        return {"error": "need both structured and prose plan sources"}
    both = sorted(by["structured"] & by["prose"])
    if not both:
        return {"error": "no session carries both plan sources"}

    plans = plans.copy()
    plans["type"] = plans.text.map(text_type)
    rows = []
    for sid in both:
        g = plans[plans.session_id == sid]
        gold = g[g.source == "structured"].type.tolist()
        pred = g[g.source == "prose"].type.tolist()
        if not gold or not pred:
            continue
        gc, pc = pd.Series(gold).value_counts(), pd.Series(pred).value_counts()
        tp = sum(min(gc.get(k, 0), pc.get(k, 0)) for k in set(gc.index) | set(pc.index))
        prec = tp / max(len(pred), 1)
        rec = tp / max(len(gold), 1)
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        rows.append({"session_id": sid, "n_gold": len(gold), "n_pred": len(pred),
                     "precision": round(prec, 4), "recall": round(rec, 4),
                     "f1": round(f1, 4)})
    d = pd.DataFrame(rows)
    return {"n_sessions": len(d), "per_session": d,
            "precision": float(d.precision.mean()), "recall": float(d.recall.mean()),
            "f1": float(d.f1.mean()), "f1_sd": float(d.f1.std())}


def score_coding_sheet(run) -> dict:
    """Prefer the BINARY column. Report the three-way only as context.

    The three-way coding produced kappa = .11 because 77% of judgements
    landed on "partial". Cohen's kappa is severely penalised when one
    rater's marginals collapse onto one category, so that statistic
    measured the coding instruction rather than the adjudicator. Binary is
    a forced choice and is also the decision the analysis actually makes.
    """
    if not SHEET.exists():
        return {"error": f"{rel(SHEET)} not found; run without --score-sheet first"}
    s = pd.read_csv(SHEET)
    from sklearn.metrics import cohen_kappa_score, confusion_matrix

    out: dict = {}
    bin_labels = ["supported", "unsupported"]
    acts_p = DATA_INTERIM / "actions_v2.parquet"
    n_actions = (pd.read_parquet(acts_p, columns=["session_id"]).groupby("session_id").size()
                 if acts_p.exists() else pd.Series(dtype=float))
    col_bin = "your_verdict_binary"
    if col_bin in s:
        b = s[s[col_bin].astype(str).str.strip().str.lower().isin(bin_labels)]
        if len(b) >= 20:
            y_you = b[col_bin].astype(str).str.strip().str.lower()
            y_llm = (b.llm_verdict.astype(str).str.strip().str.lower()
                     .replace({"partial": "supported"}))
            keep = y_llm.isin(bin_labels)
            y_you, y_llm = y_you[keep], y_llm[keep]
            out.update({
                "mode": "binary",
                "n_coded": int(len(y_you)),
                "agreement": float((y_you == y_llm).mean()),
                "kappa": float(cohen_kappa_score(y_you, y_llm, labels=bin_labels)),
                "kappa_interval": kappa_from_labels(y_you, y_llm, labels=bin_labels),
                "labels": bin_labels,
                "confusion": confusion_matrix(y_you, y_llm, labels=bin_labels).tolist(),
                "hand_coded_supported_share": float((y_you == "supported").mean()),
                "adjudicator_supported_share": float((y_llm == "supported").mean()),
            })
            if len(n_actions):
                n = b.session_id.map(n_actions)[keep]
                for label, mask in (("session has at most 12 actions", n <= 12),
                                    ("session has more than 12 actions", n > 12)):
                    if mask.sum() >= 5:
                        out.setdefault("kappa_by_window", {})[label] = kappa_from_labels(
                            y_you[mask], y_llm[mask], labels=bin_labels)

    col3 = "your_verdict_3way" if "your_verdict_3way" in s else "your_verdict"
    if col3 in s:
        labels = ["supported", "partial", "unsupported"]
        d = s[s[col3].astype(str).str.strip().str.lower().isin(labels)]
        if len(d) >= 20:
            y3 = d[col3].astype(str).str.strip().str.lower()
            l3 = d.llm_verdict.astype(str).str.strip().str.lower()
            k = d[l3.isin(labels)].index
            y3, l3 = y3.loc[k], l3.loc[k]
            three = {"n_coded": int(len(y3)),
                     "agreement": float((y3 == l3).mean()),
                     "kappa": float(cohen_kappa_score(y3, l3, labels=labels)),
                     "labels": labels,
                     "confusion": confusion_matrix(y3, l3, labels=labels).tolist(),
                     "modal_share": float(y3.value_counts(normalize=True).max())}
            if out:
                out["three_way_context"] = three
            else:
                out = {"mode": "three_way", **three}
    if not out:
        return {"error": "no column has 20+ coded rows; "
                         "the original coding tool has been retired; see validation/02_build_coding_tools.py"}
    return out


def build_report(cfg, run, plan_res, adj_res, args) -> APAReport:
    rep = APAReport("Validation of measures", rq="validation", cfg=cfg,
                    manifest=run_manifest(run, cfg))
    thr = cfg.thresholds.extractor_f1_threshold
    rep.sample(n_plan_validation_sessions=plan_res.get("n_sessions", 0),
               n_claims_hand_coded=adj_res.get("n_coded", 0) if adj_res else 0)

    if "error" not in plan_res:
        d = plan_res["per_session"]
        rep.descriptives([
            {"variable": "prose-vs-structured precision", "n": len(d), "M": d.precision.mean(),
             "SD": d.precision.std(), "Mdn": d.precision.median(),
             "min": d.precision.min(), "max": d.precision.max()},
            {"variable": "prose-vs-structured recall", "n": len(d), "M": d.recall.mean(),
             "SD": d.recall.std(), "Mdn": d.recall.median(),
             "min": d.recall.min(), "max": d.recall.max()},
            {"variable": "prose-vs-structured F1", "n": len(d), "M": d.f1.mean(),
             "SD": d.f1.std(), "Mdn": d.f1.median(),
             "min": d.f1.min(), "max": d.f1.max()},
        ], prose=(
            f"Prose plan units were compared with the structured plan steps agents "
            f"emit through TaskCreate and TaskUpdate, on the {len(d):,} sessions "
            f"carrying both (F1 = {plan_res['f1']:.3f}, SD = {plan_res['f1_sd']:.3f}). "
            f"This is an agreement measure between two narrative sources, not a "
            f"validation of extraction: the two are written at different turns and "
            f"frequently concern different sub-tasks, so low agreement is itself a "
            f"result about how agents narrate plans in two registers. Extraction "
            f"accuracy proper was hand-validated against the prose."))
        rep.assumption(
            "Prose plans vs structured Task* plans (agreement, NOT a validation)",
            f"F1 = {plan_res['f1']:.3f}",
            passed=None,
            action=("These two sources describe different turns and often different "
                    "sub-tasks, so disagreement between them is a substantive finding "
                    "about the narrative layer, not evidence that extraction failed. "
                    "Extraction accuracy is validated against the prose itself in "
                    "validation/code_plans.py."))
        lo = plan_res["f1"] - 1.96 * plan_res["f1_sd"] / np.sqrt(max(len(d), 1))
        hi = plan_res["f1"] + 1.96 * plan_res["f1_sd"] / np.sqrt(max(len(d), 1))
        rep.result("Prose plans and structured Task* plans agreed only partially",
                   test="Per-session F1 between two narrative sources",
                   stats={"n": len(d)}, p=None,
                   effect=EffectSize("F1", plan_res["f1"], (lo, hi), decimals=3))

    if adj_res and "error" not in adj_res:
        k, n = adj_res["kappa"], adj_res["n_coded"]
        interval = adj_res["kappa_interval"]
        mode = adj_res.get("mode", "binary")
        note = ""
        ctx = adj_res.get("three_way_context")
        if ctx:
            note = (f"A three-way coding of the same claims gave kappa = "
                    f"{ctx['kappa']:.3f}, but {100*ctx['modal_share']:.0f}% of those "
                    f"judgements fell in one category, which bounds kappa regardless "
                    f"of agreement; the binary coding above is the interpretable one "
                    f"and matches the decision the analysis makes.")
        rep.result("The adjudicator agreed with hand coding on claim verdicts",
                   test=f"Cohen's kappa, {mode} coding",
                   stats={"n": n, "raw agreement": round(adj_res["agreement"], 3)},
                   p=None, effect=EffectSize("kappa", k, tuple(interval["ci_bootstrap"]), decimals=3),
                   note=note)
        rep.assumption("Adjudicator reliability",
                       f"kappa = {k:.3f} on {n} hand-coded claims ({mode})",
                       passed=k >= 0.70,
                       action="" if k >= 0.70 else
                       "Below .70: report commission as model-dependent, give the raw "
                       "agreement alongside it, and state the limitation plainly.")
        rep.assumption("Base rates",
                       f"hand coded {100*adj_res.get('hand_coded_supported_share', 0):.0f}% "
                       f"supported vs adjudicator "
                       f"{100*adj_res.get('adjudicator_supported_share', 0):.0f}%",
                       passed=None,
                       action="A large gap means the two disagree on where the "
                              "threshold sits, not that either is random.")
    elif adj_res:
        rep.assumption("Adjudicator reliability", adj_res["error"], passed=None,
                       action="Fill in the coding sheet, then re-run with --score-sheet.")

    rep.method_paragraph(
        "Prose plans and structured plans are compared on sessions carrying both; this is agreement "
        "between two sources, not validation of extraction. Adjudicator verdicts are compared with the "
        "original hand coding as Cohen's kappa with a Fleiss-Cohen-Everitt standard error and a "
        "bootstrap percentile interval.")
    return rep


def _september_mix(report: str) -> dict:
    """Model-decided verdict counts and the commission rate from September's alignment report."""
    counts = {k: int(v.replace(",", "")) for k, v in re.findall(r"llm_(supported|partial|unsupported)\s+([\d,]+)", report)}
    m = re.search(r"commission rate\s+([\d.]+)%", report)
    return {"counts": counts, "commission": float(m.group(1)) / 100 if m else None}


def september(cfg, run) -> int:
    """Section 1c of Round 3: the September adjudication sheet against the rerun and the population."""
    sept = DATA_DIR / "september"
    sheet_p, report_p = sept / "adjudication_coding_sheet.csv", sept / "alignment_report.txt"
    for p in (sheet_p, report_p, DATA_PROCESSED / "claim_alignments.parquet"):
        if not p.exists():
            run.fail(f"{rel(p)} not found", "unzip the September outputs into the data folder's september/")
    seed, n_boot = cfg.run.seed, cfg.stats.bootstrap_resamples
    with run.step("verdict mix", total=4) as st:
        mix = _september_mix(report_p.read_text())
        total = sum(mix["counts"].values())
        cal = pd.read_parquet(DATA_PROCESSED / "claim_alignments.parquet")
        adj_p = DATA_PROCESSED / "adjudication_sample_1000.csv"
        sub = cal[cal.session_id.isin(set(pd.read_csv(adj_p).session_id))] if adj_p.exists() else cal.iloc[0:0]
        rerun = sub.match_method.astype(str).str.extract(r"^llm_(\w+)$")[0].value_counts().to_dict()
        r_total = sum(rerun.values())
        mix_rows = [{"verdict": v, "september_n": mix["counts"].get(v, 0),
                     "september_share": mix["counts"].get(v, 0) / total if total else None,
                     "rerun_n": int(rerun.get(v, 0)), "rerun_share": rerun.get(v, 0) / r_total if r_total else None}
                    for v in ("supported", "partial", "unsupported")]
        commission = {"september": mix["commission"],
                      "rerun_adjudicated_1000": float(1 - sub.supported.astype(float).mean()) if len(sub) else None}
        st.detail(f"{total:,} September model-decided claims")
    with run.step("reweighting the sheet") as st:
        s = pd.read_csv(sheet_p)
        s = s[s.your_verdict_binary.astype(str).str.lower().isin(["supported", "unsupported"])]
        hand = s.your_verdict_binary.str.lower().eq("supported").to_numpy()
        stratum = s.llm_verdict.str.lower()
        adj = stratum.isin(["supported", "partial"]).to_numpy()
        pop = {k: mix["counts"][k] for k in ("supported", "partial", "unsupported")}
        whole = stratified_weighted_agreement(hand, adj, stratum, pop, n_boot=n_boot, seed=seed)
        unweighted_kappa = kappa_from_labels(np.where(hand, "supported", "unsupported"),
                                             np.where(adj, "supported", "unsupported"), ["supported", "unsupported"],
                                             n_boot=n_boot, seed=seed)
        sample_shares = {k: float((stratum == k).mean()) for k in pop}
        st.detail(f"kappa {whole['unweighted']['kappa']['estimate']:.3f} unweighted, "
                  f"{whole['weighted']['kappa']['estimate']:.3f} weighted")
    with run.step("D3 split by session length") as st:
        acts = pd.read_parquet(DATA_INTERIM / "actions_v2.parquet", columns=["session_id"])
        n_act = s.session_id.map(acts.groupby("session_id").size()).to_numpy()
        cells = []
        for label, mask in (("at most 12 actions", n_act <= 12), ("more than 12 actions", n_act > 12)):
            r = stratified_weighted_agreement(hand[mask], adj[mask], stratum[mask], pop, n_boot=n_boot, seed=seed,
                                              sample_shares=sample_shares)
            cells.append({"cell": label, "n": int(mask.sum()), "by_stratum": r["strata"], **{
                f"{w}_{k}": r[w][k]["estimate"] for w in ("unweighted", "weighted") for k in ("agreement", "kappa")},
                **{f"{w}_{k}_ci": r[w][k]["ci"] for w in ("unweighted", "weighted") for k in ("agreement", "kappa")}})
        st.detail(" / ".join(f"{c['cell']}: {c['n']}" for c in cells))
    with run.step("recurrence and outputs") as st:
        units = pd.read_parquet(DATA_INTERIM / "claim_units.parquet", columns=["session_id", "text"])
        same = set(zip(units.session_id, units.text.astype(str)))
        anywhere = set(units.text.astype(str))
        sheet_all = pd.read_csv(sheet_p)
        rec = {"n_claims": len(sheet_all),
               "verbatim_in_same_session": int(sum((a, str(t)) in same for a, t in zip(sheet_all.session_id, sheet_all.text))),
               "verbatim_anywhere": int(sum(str(t) in anywhere for t in sheet_all.text))}
        res = {"verdict_mix": mix_rows, "commission": commission, "sampling_design":
               "draw_coding_sheet at the baseline commit takes n // 3 claims from each adjudicator verdict",
               "sheet": {"n": int(len(s)), "unweighted": whole["unweighted"], "unweighted_kappa_ci": {
                   "bootstrap": unweighted_kappa["ci_bootstrap"], "analytic": unweighted_kappa["ci_analytic"]},
                   "confusion_hand_rows_adjudicator_columns": unweighted_kappa["confusion"]},
               "reweighted": whole, "d3_split": cells, "recurrence": rec}
        rows = [{"analysis": "unweighted", "statistic": k, "estimate": v["estimate"], "ci_low": v["ci"][0],
                 "ci_high": v["ci"][1], "n": len(s)} for k, v in whole["unweighted"].items()]
        rows += [{"analysis": "reweighted to the verdict mix", "statistic": k, "estimate": v["estimate"],
                  "ci_low": v["ci"][0], "ci_high": v["ci"][1], "n": len(s)} for k, v in whole["weighted"].items()]
        for c in cells:
            for w in ("unweighted", "weighted"):
                for k in ("agreement", "kappa"):
                    rows.append({"analysis": f"{c['cell']}, {w}", "statistic": k, "estimate": c[f"{w}_{k}"],
                                 "ci_low": c[f"{w}_{k}_ci"][0], "ci_high": c[f"{w}_{k}_ci"][1], "n": c["n"]})
        save_csv(pd.DataFrame(rows), OUT.csv("september_validation.csv"), run)
        save_csv(pd.DataFrame(mix_rows), OUT.csv("september_verdict_mix.csv"), run)
        save_json(res, OUT.json("september_validation.json"), run, manifest=run_manifest(run, cfg, inputs=[sheet_p]))
        from src.io_utils import save_txt
        L = ["SEPTEMBER ADJUDICATION SHEET", "", "verdict mix among model-decided claims (September | rerun on 1,000 sessions)"]
        L += [f"  {r['verdict']:<12} {r['september_n']:>6,} {r['september_share']:.3f} | {r['rerun_n']:>5,} {r['rerun_share']:.3f}"
              for r in mix_rows]
        L += [f"  commission: September {commission['september']:.3f}, rerun {commission['rerun_adjudicated_1000']:.3f}", "",
              f"  sampling: {res['sampling_design']}", ""]
        L += [f"  {r['analysis']:<42} {r['statistic']:<10} {r['estimate']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}] n={r['n']}"
              for r in rows]
        L += ["", f"  recurrence: {rec['verbatim_in_same_session']} of {rec['n_claims']} claim texts recur verbatim in the "
                  f"same session, {rec['verbatim_anywhere']} anywhere"]
        save_txt("\n".join(L), OUT.txt("september_validation.txt"), run)
        st.detail("csv + json + txt")
    run.summary({"weighted kappa": f"{whole['weighted']['kappa']['estimate']:.3f}",
                 "unweighted kappa": f"{whole['unweighted']['kappa']['estimate']:.3f}"})
    run.done()
    return 0


def kappa_check(cfg, run) -> int:
    """D9: the interval for the matrix reported in the paper. Reads no data."""
    res = kappa_ci(REPORTED_MATRIX, n_boot=cfg.stats.bootstrap_resamples, seed=cfg.run.seed)
    res["matrix"] = REPORTED_MATRIX
    m = np.asarray(REPORTED_MATRIX, dtype=float)
    res["hand_supported_share"] = float(m[0].sum() / m.sum())
    res["adjudicator_supported_share"] = float(m[:, 0].sum() / m.sum())
    rows = [{"interval": "bootstrap percentile", "low": res["ci_bootstrap"][0], "high": res["ci_bootstrap"][1]},
            {"interval": "Fleiss-Cohen-Everitt 1969", "low": res["ci_analytic"][0], "high": res["ci_analytic"][1]},
            {"interval": "Cohen 1960 approximation", "low": res["ci_cohen1960"][0], "high": res["ci_cohen1960"][1]}]
    save_csv(pd.DataFrame(rows), OUT.csv("kappa_check.csv"), run)
    save_json(res, OUT.json("kappa_check.json"), run, manifest=run_manifest(run, cfg))
    from src.io_utils import save_txt
    L = [f"kappa = {res['kappa']:.3f} on n = {res['n']}, agreement {res['agreement']:.3f}"]
    L += [f"{r['interval']:<30} [{r['low']:.3f}, {r['high']:.3f}]" for r in rows]
    save_txt("\n".join(L), OUT.txt("kappa_check.txt"), run)
    run.summary({"kappa": f"{res['kappa']:.3f}", "bootstrap": str(np.round(res["ci_bootstrap"], 3))})
    run.done()
    return 0


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    seed = args.seed or cfg.run.seed
    if args.kappa_check:
        run.config_block({"mode": "kappa from the reported matrix"})
        return kappa_check(cfg, run)
    if args.september:
        run.config_block({"mode": "September coding sheet", "seed": seed})
        return september(cfg, run)
    run.config_block({"seed": seed, "mode": "score sheet" if args.score_sheet else "validate"})

    with run.step("A: plan extraction vs the structured gold set", total=4) as st:
        plan_res = score_plan_extraction(run, seed)
        st.detail(f"F1 = {plan_res['f1']:.3f} on {plan_res['n_sessions']} sessions"
                  if "error" not in plan_res else plan_res["error"][:40])
    if "error" not in plan_res and plan_res["f1"] < cfg.thresholds.extractor_f1_threshold:
        run.warn(f"Plan extractor F1 = {plan_res['f1']:.3f}, below the "
                 f"{cfg.thresholds.extractor_f1_threshold:.2f} threshold. Report it as a "
                 f"limitation rather than hiding it.")

    adj_res = None
    with run.step("B: claim adjudication") as st:
        adj_res = score_coding_sheet(run) if SHEET.exists() else None
        st.detail(f"kappa = {adj_res['kappa']:.3f}" if adj_res and "kappa" in adj_res else "no coding sheet")

    with run.step("building the report") as st:
        rep = build_report(cfg, run, plan_res, adj_res, args)
        st.detail("done")

    with run.step("writing outputs") as st:
        if "error" not in plan_res:
            save_csv(plan_res["per_session"], OUT.csv("extractor_scores.csv"), run)
        if adj_res and "error" not in adj_res:
            style(cfg)
            import matplotlib.pyplot as plt
            cm = np.array(adj_res["confusion"])
            labels = adj_res.get("labels", [])
            k = len(labels)                       # 2 for binary, 3 for three-way
            fig, ax = plt.subplots(figsize=(1.4 * k + 1.6, 1.3 * k + 1.4))
            ax.imshow(cm, cmap="Blues")
            ax.set_xticks(range(k), labels, rotation=20, ha="right")
            ax.set_yticks(range(k), labels)
            for i in range(k):
                for j in range(k):
                    ax.text(j, i, cm[i, j], ha="center", va="center",
                            color="white" if cm[i, j] > cm.max() / 2 else "black")
            ax.set_xlabel("Adjudicator"); ax.set_ylabel("Hand coded")
            ax.set_title("Claim verdict agreement")
            save(fig, OUT.figure("confusion_matrix"), cfg, run)
        save_json({"plan_extraction": {k: v for k, v in plan_res.items()
                                       if k != "per_session"},
                   "adjudication": adj_res},
                  OUT.json("extractor_scores.json"), run,
                  manifest=run_manifest(run, cfg))
        rep.save(OUT.txt("extractor_validation_apa_report.txt"), run)
        st.detail("csv + json + txt")

    run.summary({
        "plan extraction F1": f"{plan_res.get('f1', float('nan')):.3f}",
        "gold-set sessions": plan_res.get("n_sessions", 0),
        "claims hand coded": (adj_res or {}).get("n_coded", 0),
        "adjudicator kappa": f"{adj_res['kappa']:.3f}" if adj_res and "kappa" in adj_res
                             else "not yet coded",
    })
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
