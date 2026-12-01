#!/usr/bin/env python
"""Same-mapper checks, timing variants of divergence, and structured against prose plans."""

from __future__ import annotations

import argparse
import pathlib
import sys
from dataclasses import replace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.action_types import render_phrase, text_type, text_type_leftmost, text_type_rq3  # noqa: E402
from src.config import load_config                                  # noqa: E402
from src.io_utils import run_manifest, save_csv, save_json, save_txt  # noqa: E402
from src.logging_utils import fmt_int, start_run                    # noqa: E402
from src.measures import (                                          # noqa: E402
    Spec, build_sequences, compute, fit_block, load_tables, null_distribution, null_summary, plan_table, session_repo,
)
from src.paths import DATA_INTERIM, DATA_PROCESSED, DATA_RAW, Outputs, rel  # noqa: E402
from src.stats_utils import wilson_ci                               # noqa: E402

OUT = Outputs(__file__)
TIMING = ["div_time", "div_window", "div_initial", "div_pooled"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=None)
    return ap.parse_args()


MAPPERS = {"primary": text_type_leftmost, "legacy_unified": text_type, "legacy_rq3": text_type_rq3}


def calibration(actions: pd.DataFrame, past: bool, mapper=text_type_leftmost) -> tuple[pd.DataFrame, float]:
    phrases = [render_phrase(f, b if isinstance(b, str) else None, past)
               for f, b in zip(actions.fine_type, actions.action_basename)]
    mapped = pd.Series([mapper(x) for x in phrases], index=actions.index)
    table = pd.crosstab(actions.coarse_shell, mapped).reset_index()
    return table, float((mapped == actions.coarse_shell).mean())


def type_changes(t) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Coarse type distributions of plan units and claims under each mapper, and how many units change type."""
    plans = plan_table(t, Spec())
    dist, change = [], []
    for unit, texts in (("plan unit", plans.text), ("claim", t.claims.text)):
        labs = {k: [f(x) for x in texts] for k, f in MAPPERS.items()}
        for k, v in labs.items():
            vc = pd.Series(v).value_counts()
            dist += [{"unit": unit, "mapper": k, "type": ty, "n": int(n), "share": float(n / len(v))}
                     for ty, n in vc.items()]
        for a, b in (("legacy_rq3", "legacy_unified"), ("legacy_unified", "primary")):
            n = sum(x != y for x, y in zip(labs[a], labs[b]))
            change.append({"unit": unit, "from": a, "to": b, "n_units": len(texts), "n_changed": int(n),
                           "share_changed": float(n / max(len(texts), 1))})
    return pd.DataFrame(dist), pd.DataFrame(change)


def extraction_yield() -> dict:
    """Prospective spans sent to the plan extractor (fixed segmentation) and the share that yielded a plan unit."""
    sp, pu = DATA_INTERIM / "narrative_spans_v2.parquet", DATA_INTERIM / "plan_units_v2.parquet"
    if not (sp.exists() and pu.exists()):
        return {}
    spans = pd.read_parquet(sp, columns=["session_id", "turn_number", "span_role", "content"])
    long_enough = spans.content.fillna("").str.len() >= 20
    pro = spans[spans.span_role == "prospective"]
    sent = pro[long_enough[pro.index]]
    units = pd.read_parquet(pu, columns=["session_id", "turn_number", "source"])
    prose = units[units.source == "prose"][["session_id", "turn_number"]].drop_duplicates()
    has = sent.set_index(["session_id", "turn_number"]).index.isin(pd.MultiIndex.from_frame(prose))
    lo, hi = wilson_ci(int(has.sum()), len(sent))
    return {"prospective_spans": int(len(pro)), "sent_20_chars_or_more": int(len(sent)),
            "under_20_chars": int(len(pro) - len(sent)), "sent_with_a_plan_unit": int(has.sum()),
            "share_with_a_plan_unit": float(has.mean()) if len(sent) else None, "share_ci": [lo, hi],
            "self_reports_sent": int((long_enough & (spans.span_role == "retrospective")).sum())}


def _population() -> set | None:
    p = DATA_RAW / "swechat" / "sessions.parquet"
    return set(pd.read_parquet(p, columns=["session_id"]).session_id) if p.exists() else None


POP = _population()


def relation(m: pd.DataFrame, repo: pd.Series, col: str) -> dict:
    if POP is not None:
        m = m[m.session_id.isin(POP)]
    d = m.assign(repo_id=m.session_id.map(repo), divergence=m[col]).dropna(subset=["divergence"])
    r = d[d.repair.notna()]
    pos = r[r.divergence > 0]
    a, b = fit_block(r), fit_block(pos)
    z = r[r.divergence == 0]
    return {"n": len(d), "mean": float(d.divergence.mean()), "median": float(d.divergence.median()),
            "share_zero": float((d.divergence == 0).mean()), "n_repair": len(r),
            "b_all": a["b"], "rho_all": a["rho"], "n_div_pos": b["n"], "b_div_pos": b["b"],
            "b_div_pos_ci_low": b["ci_low"], "b_div_pos_ci_high": b["ci_high"], "rho_div_pos": b["rho"],
            "n_at_zero": len(z), "share_repair_positive_at_zero": float((z.repair > 0).mean()) if len(z) else None}


def variant_nulls(s, m: pd.DataFrame, col: str, variant: str, n_perm: int, seed: int) -> list[dict]:
    """N1 and N2 for one divergence definition, on the sessions with divergence above zero."""
    div = m[col].to_numpy(dtype=float)
    inpop = m.session_id.isin(POP).to_numpy() if POP is not None else np.ones(len(m), bool)
    return [{"variant": variant, **null_summary(null_distribution(s, div, kind, n_perm, seed + j, (div > 0) & inpop))}
            for j, kind in enumerate(("N1", "N2"))]


def f1_types(a: list[str], b: list[str]) -> float:
    ca, cb = pd.Series(a).value_counts(), pd.Series(b).value_counts()
    tp = sum(min(ca.get(k, 0), cb.get(k, 0)) for k in set(ca.index) | set(cb.index))
    p, r = tp / max(len(b), 1), tp / max(len(a), 1)
    return 2 * p * r / (p + r) if p + r else 0.0


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    seed = args.seed or cfg.run.seed
    needed = DATA_PROCESSED / "claim_alignments_v2.parquet"
    run.config_block({"permutations": args.n_perm, "seed": seed})
    if not needed.exists():
        run.fail(f"{rel(needed)} not found", "run data_processing/01 to 03 first")

    with run.step("loading tables", total=5) as st:
        t = load_tables(DATA_INTERIM, DATA_PROCESSED)
        sp_ = DATA_RAW / "swechat" / "sessions.parquet"
        repo = session_repo(t.actions, pd.read_parquet(sp_, columns=["session_id", "repo_id"]) if sp_.exists() else None)
        st.detail(f"{fmt_int(len(t.actions))} actions")

    with run.step("mapper calibration") as st:
        cal_imp, agree_imp = calibration(t.actions, False)
        cal_past, agree_past = calibration(t.actions, True)
        _, agree_imp_legacy = calibration(t.actions, False, text_type)
        _, agree_past_legacy = calibration(t.actions, True, text_type)
        dist, changes = type_changes(t)
        st.detail(f"agreement {agree_imp:.3f} imperative, {agree_past:.3f} past tense")

    text_rows, variant_null_rows = [], []
    with run.step("repair with a text-typed log") as st:
        for k, (label, spec, explore) in enumerate((
                ("tool-name log (primary)", Spec(), False),
                ("text-typed log, imperative phrases", replace(Spec(), text_log=True), False),
                ("text-typed log, past-tense phrases", replace(Spec(), text_log=True, past_phrases=True), True))):
            s = build_sequences(t, spec)
            m = compute(t, spec, s)
            text_rows.append({"log_typing": label, "exploratory": explore, **relation(m, repo, "divergence")})
            if k:
                variant_null_rows += variant_nulls(s, m, "divergence", label, args.n_perm, seed + 200 + 10 * k)
        st.detail(f"{len(text_rows)} variants, N1 and N2 for the text-typed logs")

    with run.step("timing variants") as st:
        s = build_sequences(t, Spec())
        m = compute(t, Spec(), s)
        timing = pd.DataFrame([{"definition": c, **relation(m, repo, c)} for c in TIMING])
        for k, c in enumerate(TIMING):
            variant_null_rows += variant_nulls(s, m, c, c, args.n_perm, seed + 300 + 10 * k)
        st.detail(f"{len(timing)} definitions, N1 and N2 for each")

    source_rows, source_nulls = [], []
    with run.step("structured and prose plans") as st:
        for offset, source in enumerate(("structured", "prose", "both")):
            spec = replace(Spec(), source=source)
            s = build_sequences(t, spec)
            m = compute(t, spec, s)
            source_rows.append({"source": source, **relation(m, repo, "divergence")})
            div = m.divergence.to_numpy()
            inpop = m.session_id.isin(POP).to_numpy() if POP is not None else np.ones(len(m), bool)
            for j, kind in enumerate(("N1", "N2")):
                res = null_distribution(s, div, kind, args.n_perm, seed + 100 + offset * 10 + j, (div > 0) & inpop)
                source_nulls.append({"source": source, **null_summary(res)})
        plans = plan_table(t, Spec())
        by = plans.groupby("source").session_id.apply(set)
        both = sorted(by.get("structured", set()) & by.get("prose", set()))
        rows = []
        for sid, g in plans[plans.session_id.isin(both)].groupby("session_id"):
            st_txt, pr_txt = g[g.source == "structured"].text, g[g.source == "prose"].text
            rows.append({"session_id": sid,
                         "f1": f1_types([text_type_leftmost(x) for x in st_txt], [text_type_leftmost(x) for x in pr_txt]),
                         "f1_legacy_mapper": f1_types([text_type(x) for x in st_txt], [text_type(x) for x in pr_txt])})
        v1 = t.plans_v1
        by1 = v1.groupby("source").session_id.apply(set)
        both1 = sorted(by1.get("structured", set()) & by1.get("prose", set()))
        paper_f1 = [f1_types([text_type(x) for x in g[g.source == "structured"].text],
                             [text_type(x) for x in g[g.source == "prose"].text])
                    for _, g in v1[v1.session_id.isin(both1)].groupby("session_id")]
        agree = pd.DataFrame(rows)
        st.detail(f"{len(agree)} sessions carry both sources")

    with run.step("writing outputs") as st:
        save_csv(cal_imp, OUT.csv("mapper_calibration_imperative.csv"), run)
        save_csv(cal_past, OUT.csv("mapper_calibration_past_tense.csv"), run)
        save_csv(dist, OUT.csv("text_type_distribution_by_mapper.csv"), run)
        save_csv(changes, OUT.csv("text_type_changes.csv"), run)
        save_csv(pd.DataFrame(text_rows), OUT.csv("repair_text_typed_log.csv"), run)
        save_csv(timing, OUT.csv("timing_variants.csv"), run)
        save_csv(pd.DataFrame(variant_null_rows), OUT.csv("timing_and_text_log_nulls.csv"), run)
        save_csv(pd.DataFrame(source_rows), OUT.csv("source_variants.csv"), run)
        save_csv(pd.DataFrame(source_nulls), OUT.csv("source_variant_nulls.csv"), run)
        res = {"mapper_agreement_imperative": agree_imp, "mapper_agreement_past_tense": agree_past,
               "mapper_agreement_imperative_legacy": agree_imp_legacy,
               "mapper_agreement_past_tense_legacy": agree_past_legacy,
               "type_changes": changes.to_dict("records"),
               "n_sessions_both_sources": len(agree), "both_sources_f1_mean": float(agree.f1.mean()) if len(agree) else None,
               "both_sources_f1_sd": float(agree.f1.std()) if len(agree) else None,
               "both_sources_f1_mean_legacy_mapper": float(agree.f1_legacy_mapper.mean()) if len(agree) else None,
               "both_sources_f1_sd_legacy_mapper": float(agree.f1_legacy_mapper.std()) if len(agree) else None,
               "paper_rule_sessions_both_sources": len(both1),
               "paper_rule_both_sources_f1_mean": float(np.mean(paper_f1)) if paper_f1 else None,
               "paper_rule_both_sources_f1_sd": float(np.std(paper_f1, ddof=1)) if len(paper_f1) > 1 else None,
               "text_typed_log": text_rows, "timing": timing.to_dict("records"),
               "sources": source_rows, "source_nulls": source_nulls, "timing_and_text_log_nulls": variant_null_rows,
               "extraction_yield": extraction_yield()}
        save_json(res, OUT.json("mapper_timing_source.json"), run, manifest=run_manifest(run, cfg, inputs=[needed]))
        L = ["=" * 78, "  MAPPER, TIMING AND SOURCE VARIANTS", "=" * 78, "",
             f"  mapper agreement (primary): imperative {agree_imp:.3f}, past tense {agree_past:.3f}",
             f"  mapper agreement (legacy unified): imperative {agree_imp_legacy:.3f}, past tense {agree_past_legacy:.3f}",
             f"  sessions with both plan sources: {len(agree):,}",
             f"  F1 between sources: {res['both_sources_f1_mean']}", ""]
        L += [f"  {r.definition:<14} n={r.n:>6,} mean={r.mean:.3f} median={r.median:.3f} zero={r.share_zero:.3f}"
              for r in timing.itertuples()]
        save_txt("\n".join(L), OUT.txt("mapper_timing_source_report.txt"), run)
        st.detail("csv + json + txt")

    run.summary({"mapper agreement (imperative)": f"{agree_imp:.3f}", "sessions with both sources": len(agree)})
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
