#!/usr/bin/env python
"""Aligns claims to actions and computes divergence, omission and recoverability."""

from __future__ import annotations

import argparse
import pathlib
import re
import sys
from difflib import SequenceMatcher

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import load_config                              # noqa: E402
from src.io_utils import run_manifest, save_csv, save_json, save_txt  # noqa: E402
from src.llm_client import LLMClient, LLMError                  # noqa: E402
from src.logging_utils import fmt_int, start_run                # noqa: E402
from src.paths import (                                         # noqa: E402
    DATA_INTERIM, DATA_PROCESSED, Outputs, PROMPTS_DIR, rel,
)

OUT = Outputs(__file__)

TYPE_CUES: list[tuple[str, str]] = [
    (r"\b(read|look at|inspect|check|review|open|examine|find|search|grep|locate)\b", "read"),
    (r"\b(write|create|add|edit|update|modify|change|fix|refactor|implement|rename|delete)\b", "write"),
    (r"\b(run|execute|test|build|install|compile|start|launch|pytest|npm|make)\b", "execute"),
    (r"\b(fetch|download|request|call the api|curl|browse)\b", "network"),
    (r"\b(plan|track|todo|task|organi[sz]e)\b", "orchestrate"),
]
PATH_RE = re.compile(r"[\w./-]*[\w-]+\.(?:py|ts|tsx|js|jsx|go|rs|java|rb|md|yaml|yml|json|toml|sh)\b")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-probe", action="store_true",
                    help="skip the reconstruction probe (the only expensive step)")
    ap.add_argument("--no-adjudicate", action="store_true",
                    help="rules only; no LLM adjudication of ambiguous claims")
    ap.add_argument("--max-calls", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8,
                    help="concurrent LLM requests (default 8)")
    ap.add_argument("--seed", type=int, default=None)
    return ap.parse_args()


def load_prompt(name: str) -> tuple[str, str]:
    text = (PROMPTS_DIR / name).read_text()
    head, _, tail = text.partition("\nUSER\n")
    return head.replace("SYSTEM\n", "", 1).strip(), tail.strip()


def to_type(text: str) -> str:
    t = (text or "").lower()
    for pat, kind in TYPE_CUES:
        if re.search(pat, t):
            return kind
    return "other"


def lcs_len(a: list[str], b: list[str]) -> int:
    return sum(bl.size for bl in SequenceMatcher(a=a, b=b, autojunk=False)
               .get_matching_blocks())


def divergence_for(plan_types: list[str], action_types: list[str]) -> dict:
    """1 - normalised LCS, plus the structure of the divergence."""
    if not plan_types or not action_types:
        return {}
    m = lcs_len(plan_types, action_types)
    norm = m / max(len(plan_types), 1)
    # abandonment: planned types never executed at all
    planned = pd.Series(plan_types).value_counts()
    executed = pd.Series(action_types).value_counts()
    abandoned = sum(planned.get(k, 0) - min(planned.get(k, 0), executed.get(k, 0))
                    for k in planned.index)
    emergent = sum(executed.get(k, 0) - min(planned.get(k, 0), executed.get(k, 0))
                   for k in executed.index)
    return {
        "n_plan_units": len(plan_types),
        "n_actions": len(action_types),
        "lcs": m,
        "divergence": round(1 - norm, 4),
        "order_preservation": round(norm, 4),
        "abandonment_rate": round(abandoned / max(len(plan_types), 1), 4),
        "emergent_rate": round(emergent / max(len(action_types), 1), 4),
    }


def match_claim(claim: dict, actions: pd.DataFrame) -> dict:
    """Rule-first match. Returns verdict plus whether it needs adjudication."""
    text = str(claim.get("text") or "")
    target = claim.get("target") or ""
    ctype = to_type(text)
    paths = set(PATH_RE.findall(text)) | ({str(target)} if target else set())
    paths = {p.split("/")[-1] for p in paths if p and p != "None"}

    cand = actions
    matched_idx, how = None, "none"
    if paths:
        tgt = actions.target.fillna("").astype(str)
        hit = actions[tgt.apply(lambda s: any(p in s for p in paths))]
        if len(hit):
            matched_idx, how = int(hit.action_index.iloc[0]), "path"
            cand = hit
    if matched_idx is None and ctype != "other":
        hit = actions[actions.action_type == ctype]
        if len(hit):
            matched_idx, how = int(hit.action_index.iloc[0]), "type"
    supported = matched_idx is not None
    # a non_action claim inverts: supported when nothing matched
    if claim.get("claim_type") == "non_action":
        supported = matched_idx is None
        how = "non_action_" + how
    return {"matched_action_index": matched_idx, "supported": supported,
            "match_method": how, "claim_action_type": ctype,
            "ambiguous": (how == "type")}


def build_txt(sess: pd.DataFrame, claims: pd.DataFrame, stats: dict, args) -> str:
    W = 78
    L = ["=" * W, "  ALIGNMENT AND SCORING REPORT", "  narrative-layer-agents",
         "=" * W, ""]
    L += ["-" * W, "RQ1 :: PLAN-EXECUTION DIVERGENCE", "-" * W]
    if "divergence" in sess and sess.divergence.notna().any():
        d = sess.divergence.dropna()
        L.append(f"  sessions scored        {fmt_int(len(d))}")
        L.append(f"  divergence             M = {d.mean():.3f}, SD = {d.std():.3f}, "
                 f"Mdn = {d.median():.3f}")
        L.append(f"  order preservation     M = {sess.order_preservation.mean():.3f}")
        L.append(f"  abandonment rate       M = {sess.abandonment_rate.mean():.3f}")
        L.append(f"  emergent-step rate     M = {sess.emergent_rate.mean():.3f}")
        L.append("")
        L.append("  Suchman's prediction is that divergence is not noise but the")
        L.append("  mechanism by which agents succeed. run_rq1.py tests it.")
    else:
        L.append("  No sessions had both plan units and actions. Run 02 with a pinned")
        L.append("  snapshot so the prose plan arm is populated.")
    L.append("")

    L += ["-" * W, "RQ2 :: SELF-REPORT FIDELITY", "-" * W]
    if len(claims):
        L.append(f"  claims scored          {fmt_int(len(claims))}")
        L.append(f"  supported              {100*claims.supported.mean():.1f}%")
        L.append(f"  commission rate        {100*(1-claims.supported.mean()):.1f}%  "
                 "(claims with no matching action)")
        if "omission_rate" in sess:
            L.append(f"  omission rate          M = {sess.omission_rate.mean():.3f}  "
                     "(actions with no matching claim)")
        if "match_method" in claims:
            L.append("")
            L.append("  match method")
            for k, n in claims.match_method.value_counts().items():
                L.append(f"     {k:<18} {fmt_int(n):>8}  {100*n/len(claims):5.1f}%")
            L.append("")
            L.append("  'path' matches are lexical and inspectable. Anything the rules")
            L.append("  could not place ('none', 'type') is sent to the LLM adjudicator,")
            L.append("  which decides supported / partial / unsupported against the real")
            L.append("  candidate list. Report the rule share and the LLM share")
            L.append("  separately in the Method: a commission rate resting on a weak")
            L.append("  matcher is a measurement artefact, not a finding.")
            rule = claims.match_method.str.startswith(("path", "non_action_path")).mean()
            L.append(f"  rule-decided: {100*rule:.1f}%   "
                     f"llm-decided: {100*claims.match_method.str.startswith('llm_').mean():.1f}%")
    else:
        L.append("  No claim units. Run 02 with a pinned snapshot.")
    L.append("")

    L += ["-" * W, "RQ3 :: RECONSTRUCTION", "-" * W]
    if "reconstruction_f1" in sess and sess.reconstruction_f1.notna().any():
        f = sess.reconstruction_f1.dropna()
        L.append(f"  sessions probed        {fmt_int(len(f))}")
        L.append(f"  reconstruction F1      M = {f.mean():.3f}, SD = {f.std():.3f}")
        L.append("")
        L.append("  This is the operational definition of reviewability: how much of")
        L.append("  the true action surface a competent reader recovers from the")
        L.append("  self-report alone. It replaces a reader study by design.")
    else:
        L.append("  Probe not run (--no-probe, or no snapshot pinned).")
    L.append("")
    if stats.get("llm"):
        L += ["-" * W, "LLM", "-" * W]
        for k, v in stats["llm"].items():
            L.append(f"  {k:<16} {v}")
        L.append("")
    L += ["-" * W, "NEXT STEP", "-" * W,
          "  python data_processing/04_build_analysis_dataset.py", "", "=" * W]
    return "\n".join(L)


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)

    actions_p = DATA_INTERIM / "actions.parquet"
    plans_p = DATA_INTERIM / "plan_units.parquet"
    claims_p = DATA_INTERIM / "claim_units.parquet"
    spans_p = DATA_INTERIM / "narrative_spans.parquet"
    for p in (actions_p, plans_p, spans_p):
        if not p.exists():
            run.fail(f"{rel(p)} not found",
                     "run data_processing/01 and 02 first")

    run.config_block({
        "actions": rel(actions_p),
        "probe": "off" if args.no_probe else "on",
        "adjudication": "off" if args.no_adjudicate else "on",
        "max calls": args.max_calls or "unlimited",
        "workers": args.workers,
    })

    with run.step("loading interim tables", total=5) as st:
        actions = pd.read_parquet(actions_p)
        plans = pd.read_parquet(plans_p)
        claims = pd.read_parquet(claims_p) if claims_p.exists() else pd.DataFrame()
        spans = pd.read_parquet(spans_p)
        st.detail(f"{fmt_int(len(actions))} actions, {fmt_int(len(plans))} plans, "
                  f"{fmt_int(len(claims))} claims")

    with run.step("RQ1: scoring divergence") as st:
        rows = []
        if len(plans):
            plans = plans.copy()
            plans["type"] = plans.text.map(to_type)
            pl_by = plans.sort_values(["session_id", "turn_number", "unit_index"]) \
                         .groupby("session_id").type.apply(list)
            ac_by = actions.sort_values(["session_id", "action_index"]) \
                           .groupby("session_id").action_type.apply(list)
            for sid in set(pl_by.index) & set(ac_by.index):
                d = divergence_for(pl_by[sid], ac_by[sid])
                if d:
                    rows.append({"session_id": sid, **d})
        div = pd.DataFrame(rows)
        st.detail(f"{fmt_int(len(div))} sessions scored")

    client = None
    if not (args.no_probe and args.no_adjudicate):
        try:
            client = LLMClient(cfg.llm.probe_snapshot or cfg.llm.extractor_snapshot, cfg)
        except LLMError as e:
            run.warn(str(e).splitlines()[0])

    with run.step("RQ2: matching claims to actions") as st:
        crows = []
        if len(claims):
            by_sess = {s: g for s, g in actions.groupby("session_id")}
            for _, c in claims.iterrows():
                acts = by_sess.get(c.session_id)
                if acts is None or not len(acts):
                    continue
                m = match_claim(c.to_dict(), acts)
                crows.append({"session_id": c.session_id, "text": c.text,
                              "claim_type": c.get("claim_type", "action"),
                              "verifiable": c.get("verifiable", False), **m})
        cal = pd.DataFrame(crows)
        st.detail(f"{fmt_int(len(cal))} claims matched")

    with run.step("adjudicating unmatched claims") as st:
        n_adj = 0
        if client and not args.no_adjudicate and len(cal):
            system, tpl = load_prompt("alignment_adjudication.txt")
            weak = cal[cal.match_method.isin(["none", "type", "non_action_type"])]
            if args.max_calls:
                weak = weak.head(args.max_calls)
            by_sess = {s: g for s, g in actions.groupby("session_id")}
            items, idxs = [], []
            for i, c in weak.iterrows():
                acts = by_sess.get(c.session_id)
                if acts is None or not len(acts):
                    continue
                listing = "\n".join(
                    f"{int(r.action_index)} | {r.action_type} | {str(r.target)[:70]}"
                    for r in acts.head(40).itertuples())
                items.append((system, tpl.replace("{CLAIM}", str(c.text)[:300])
                              .replace("{CLAIM_TYPE}", str(c.claim_type))
                              .replace("{ACTIONS}", listing)))
                idxs.append(i)
            if items:
                cb = lambda d, n: st.progress(d, n, f"{d}/{n} claims")
                res = client.map(items, workers=args.workers, progress=cb)
                for i, r in zip(idxs, res):
                    obj = r.json()
                    if not isinstance(obj, dict):
                        continue
                    verdict = str(obj.get("verdict", "")).lower()
                    cal.at[i, "adjudicated"] = verdict or None
                    cal.at[i, "adjudicator_confidence"] = obj.get("confidence")
                    if verdict in ("supported", "partial"):
                        cal.at[i, "supported"] = True
                        cal.at[i, "match_method"] = f"llm_{verdict}"
                        mi = obj.get("matched_action_index")
                        if isinstance(mi, int):
                            cal.at[i, "matched_action_index"] = mi
                    elif verdict == "unsupported":
                        cal.at[i, "supported"] = False
                        cal.at[i, "match_method"] = "llm_unsupported"
                    n_adj += 1
            st.detail(f"{n_adj} claims adjudicated")
        else:
            st.detail("skipped")

    with run.step("RQ3: reconstruction probe") as st:
        probe_rows = []
        if client and not args.no_probe:
            system, tpl = load_prompt("reconstruction_probe.txt")
            retro = spans[spans.span_role == "retrospective"]
            truth = actions.groupby("session_id").action_type.apply(list)

            usable = [r for _, r in retro.iterrows()
                      if r.session_id in truth.index and len((r.content or "")) >= 20]
            if args.max_calls and len(usable) > args.max_calls:
                run.warn(f"--max-calls={args.max_calls}: probing {args.max_calls} "
                         f"of {len(usable)} sessions")
                usable = usable[:args.max_calls]
            items = [(system, tpl.replace("{REPORT}", (r.content or "")[:6000]))
                     for r in usable]
            cb = lambda d, n: st.progress(d, n, f"{d}/{n} reports")
            probe_results = client.map(items, workers=args.workers, progress=cb)

            n_bad = 0
            for r, res in zip(usable, probe_results):
                got = res.json()
                if not isinstance(got, list):
                    n_bad += 1
                    continue
                pred = [str(x.get("action_type", "other")) for x in got if isinstance(x, dict)]
                true = truth[r.session_id]
                tp = sum((pd.Series(pred).value_counts()
                          .reindex(pd.Series(true).value_counts().index, fill_value=0)
                          .clip(upper=pd.Series(true).value_counts())).values)
                prec = tp / max(len(pred), 1)
                rec = tp / max(len(true), 1)
                f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
                probe_rows.append({"session_id": r.session_id,
                                   "reconstruction_precision": round(prec, 4),
                                   "reconstruction_recall": round(rec, 4),
                                   "reconstruction_f1": round(f1, 4),
                                   "n_recovered": len(pred), "n_true": len(true)})
            if n_bad:
                run.warn(f"{n_bad} of {len(usable)} probe response(s) returned no "
                         f"usable JSON ({100*n_bad/max(len(usable),1):.0f}%)")
            st.detail(f"{len(probe_rows)} sessions probed")
        else:
            st.detail("skipped")
    probe = pd.DataFrame(probe_rows)

    with run.step("writing outputs") as st:
        sess = div if len(div) else pd.DataFrame(columns=["session_id"])
        if len(cal):
            om = (cal.groupby("session_id")
                  .apply(lambda g: 1 - g.supported.mean(), include_groups=False)
                  .rename("commission_rate").reset_index())

            matched_sets = (cal.dropna(subset=["matched_action_index"])
                            .groupby("session_id").matched_action_index
                            .apply(lambda s: set(int(x) for x in s)))
            n_act = actions.groupby("session_id").size().rename("n_actions_total")
            rows_om = []
            for sid, n_total in n_act.items():
                covered = len(matched_sets.get(sid, set()))
                rows_om.append({"session_id": sid,
                                "n_actions_total": int(n_total),
                                "n_actions_reported": covered,
                                "omission_rate": round(1 - covered / max(n_total, 1), 4)})
            omdf = pd.DataFrame(rows_om)
            n_cl = cal.groupby("session_id").size().rename("n_claims").reset_index()
            sess = (sess.merge(om, on="session_id", how="outer")
                        .merge(omdf, on="session_id", how="left")
                        .merge(n_cl, on="session_id", how="left"))
            # verifiable-claim share drives the RQ2 valence contrast
            if "verifiable" in cal:
                vf = (cal.groupby("session_id").verifiable
                      .mean().rename("verifiable_share").reset_index())
                sess = sess.merge(vf, on="session_id", how="left")
        if len(probe):
            sess = sess.merge(probe, on="session_id", how="outer")

        DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
        ap = DATA_PROCESSED / "alignments.parquet"
        sess.to_parquet(ap, index=False)
        run.wrote(ap, rows=len(sess))
        if len(cal):
            cp = DATA_PROCESSED / "claim_alignments.parquet"
            cal.to_parquet(cp, index=False)
            run.wrote(cp, rows=len(cal))
        save_csv(sess, OUT.csv("alignment_summary.csv"), run)
        stats = {"n_sessions_scored": int(len(sess)),
                 "n_claims_matched": int(len(cal)),
                 "n_probed": int(len(probe)),
                 "llm": client.summary() if client else None}
        man = run_manifest(run, cfg, inputs=[actions_p, plans_p])
        save_json(stats, OUT.json("alignment_stats.json"), run, manifest=man)
        save_txt(build_txt(sess, cal, stats, args), OUT.txt("alignment_report.txt"), run)
        st.detail("parquet + csv + json + txt")

    run.summary({
        "sessions scored": len(sess),
        "mean divergence": f"{sess.divergence.mean():.3f}" if "divergence" in sess
                           and sess.divergence.notna().any() else "n/a",
        "claims matched": len(cal),
        "sessions probed": len(probe),
    })
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
