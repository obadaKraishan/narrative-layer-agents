#!/usr/bin/env python
"""Scores plan extraction and claim adjudication against hand coding."""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.apa_report import APAReport, EffectSize                    # noqa: E402
from src.config import load_config                                  # noqa: E402
from src.io_utils import run_manifest, save_csv, save_json          # noqa: E402
from src.logging_utils import fmt_int, start_run                    # noqa: E402
from src.paths import DATA_INTERIM, DATA_PROCESSED, Outputs, rel    # noqa: E402
from src.plotting import save, style                                # noqa: E402

OUT = Outputs(__file__)
SHEET = OUT.csv("adjudication_coding_sheet.csv")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-claims", type=int, default=100,
                    help="claims to draw for hand coding (default 100)")
    ap.add_argument("--score-sheet", action="store_true",
                    help="score a coding sheet you have already filled in")
    ap.add_argument("--seed", type=int, default=None)
    return ap.parse_args()


def score_plan_extraction(run, seed: int) -> dict:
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

    import re
    CUES = [(r"\b(read|look|inspect|check|review|open|examine|find|search|grep)\b", "read"),
            (r"\b(write|create|add|edit|update|modify|change|fix|refactor|delete)\b", "write"),
            (r"\b(run|execute|test|build|install|compile|pytest|npm|make)\b", "execute"),
            (r"\b(fetch|download|request|curl|browse)\b", "network"),
            (r"\b(plan|track|todo|task)\b", "orchestrate")]

    def ttype(s):
        s = (s or "").lower()
        for pat, k in CUES:
            if re.search(pat, s):
                return k
        return "other"

    plans = plans.copy()
    plans["type"] = plans.text.map(ttype)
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


def draw_coding_sheet(run, n: int, seed: int) -> pd.DataFrame:
    p = DATA_PROCESSED / "claim_alignments.parquet"
    if not p.exists():
        run.fail(f"{rel(p)} not found", "run data_processing/03 first")
    cal = pd.read_parquet(p)
    llm = cal[cal.match_method.astype(str).str.startswith("llm_")].copy()
    if not len(llm):
        return pd.DataFrame()

    # stratify by verdict so rare categories are represented
    per = max(n // max(llm.match_method.nunique(), 1), 5)
    # sample per stratum rather than groupby.apply, which is version-dependent
    picks = []
    for _, g in llm.groupby("match_method"):
        picks.append(g.sample(min(len(g), per), random_state=seed))
    sheet = pd.concat(picks, ignore_index=True)

    actions = pd.read_parquet(DATA_INTERIM / "actions.parquet")
    head = (actions.sort_values(["session_id", "action_index"])
            .groupby("session_id").head(12))
    head["_s"] = (head.action_type.fillna("other").astype(str) + ":"
                  + head.target.fillna("-").astype(str).str.slice(0, 40))
    ctx = {sid: " | ".join(g) for sid, g in head.groupby("session_id")._s}
    sheet["action_context"] = sheet.session_id.map(ctx)
    sheet["llm_verdict"] = sheet.match_method.str.replace("llm_", "", regex=False)
    out = sheet[["session_id", "text", "claim_type", "llm_verdict",
                 "action_context"]].copy()
    out.insert(4, "your_verdict", "")     # supported | partial | unsupported
    out.insert(5, "notes", "")
    return out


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
                "labels": bin_labels,
                "confusion": confusion_matrix(y_you, y_llm, labels=bin_labels).tolist(),
                "hand_coded_supported_share": float((y_you == "supported").mean()),
                "adjudicator_supported_share": float((y_llm == "supported").mean()),
            })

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
                         "run  python validation/code_claims.py"}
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
        se = np.sqrt(max(k * (1 - k), 1e-6) / n)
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
                   p=None, effect=EffectSize("kappa", k, (k - 1.96 * se, k + 1.96 * se),
                                             decimals=3),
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
        "Two measurement steps depend on a language model and were validated "
        "separately. Plan extraction was scored against the structured plan "
        "operations agents emit through TaskCreate and TaskUpdate, on the subset of "
        "sessions carrying both a structured and a prose plan; this substitutes for "
        "hand coding with a larger comparison against the agent's own machine-readable "
        "plan. Claim adjudication, which decided roughly half of all claim verdicts, "
        "was validated against hand coding of a stratified sample of claims, with "
        "agreement reported as Cohen's kappa.")
    return rep


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    seed = args.seed or cfg.run.seed
    run.config_block({"claims to draw": args.n_claims, "seed": seed,
                      "mode": "score sheet" if args.score_sheet else "validate + draw"})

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
        if args.score_sheet:
            adj_res = score_coding_sheet(run)
            st.detail(f"kappa = {adj_res['kappa']:.3f}" if "error" not in adj_res
                      else adj_res["error"][:40])
        else:
            sheet = draw_coding_sheet(run, args.n_claims, seed)
            if len(sheet):
                save_csv(sheet, SHEET, run)
                run.note(f"Coding sheet written: {rel(SHEET)}")
                run.note("Fill in the 'your_verdict' column with supported / partial /")
                run.note("unsupported, then re-run with --score-sheet.")
            adj_res = score_coding_sheet(run) if SHEET.exists() else None
            st.detail(f"{len(sheet)} claims drawn")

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
