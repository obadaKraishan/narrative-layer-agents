#!/usr/bin/env python
"""Aligns claims to actions and computes divergence, omission and repair."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.action_types import PATH_RE, text_type  # noqa: E402
from src.config import load_config                              # noqa: E402
from src.coverage import (                                      # noqa: E402
    build_log, collision_share, corrected_one_to_one, floor, one_to_many, report_checks, strict_matches,
)
from src.io_utils import redact_paths, run_manifest, save_csv, save_json, save_txt  # noqa: E402
from src.llm_client import LLMClient, LLMError                  # noqa: E402
from src.logging_utils import fmt_int, start_run                # noqa: E402
from src.measures import Spec, Tables, compute                  # noqa: E402
from src.paths import (                                         # noqa: E402
    DATA_INTERIM, DATA_PROCESSED, Outputs, PROMPTS_DIR, rel,
)
from src.sequences import ratcliff_length                       # noqa: E402

OUT = Outputs(__file__)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--legacy", action="store_true",
                    help="run the submitted paper's matching and adjudication path")
    ap.add_argument("--dry-run", action="store_true", help="make no model calls and write no tables")
    ap.add_argument("--allow-spend", action="store_true", help="legacy path: permit model calls")
    ap.add_argument("--no-probe", action="store_true", help="legacy path: skip the reconstruction probe")
    ap.add_argument("--no-adjudicate", action="store_true", help="legacy path: rules only")
    ap.add_argument("--max-calls", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=None)
    return ap.parse_args()


def load_prompt(name: str) -> tuple[str, str]:
    text = (PROMPTS_DIR / name).read_text()
    head, _, tail = text.partition("\nUSER\n")
    return head.replace("SYSTEM\n", "", 1).strip(), tail.strip()


to_type = text_type
lcs_len = ratcliff_length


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


def legacy_main(args, cfg, run) -> int:
    """The submitted paper's path: rule matching, adjudication, probe. Not rerun."""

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

    if args.dry_run:
        run.note("dry run of the legacy path: no calls made; see the corrected path for cache counts")
        run.done()
        return 0

    if not (args.no_probe and args.no_adjudicate) and not args.allow_spend:
        run.fail("The legacy adjudication and probe path can call a model, and spending is off.",
                 "Pass --no-probe --no-adjudicate, or --allow-spend if a re-run is really intended.")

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


def align_claim_tables(units: pd.DataFrame, cal: pd.DataFrame, action_sessions: set) -> pd.DataFrame:
    """Attach target and claim_index to the cached verdicts, by position."""
    kept = units[units.session_id.isin(action_sessions)].reset_index(drop=True)
    if len(kept) != len(cal) or (kept.text.astype(str).values != cal.text.astype(str).values).any():
        raise ValueError("claim_units and claim_alignments do not line up row for row")
    out = cal.copy()
    out["target"] = kept.target.values if "target" in kept else None
    out["claim_index"] = out.groupby("session_id").cumcount()
    return out


def score_sessions(actions, cal, sample, reports):
    """Per-session omission under each matcher, plus claim and action coverage rows."""
    groups = {s: g for s, g in actions.groupby("session_id", sort=False)}
    by_c = {s: g.sort_values("claim_index") for s, g in cal.groupby("session_id", sort=False)}
    sess, claim_rows, act_rows, match_rows = [], [], [], []
    for sid in sample:
        g = groups[sid]
        n = len(g)
        ep1 = g.episode_id.to_numpy()
        ep2 = g.episode_secondary.to_numpy()
        c = by_c.get(sid)
        n_claims = 0 if c is None else len(c)
        log = build_log(g)
        pos_of = {idx: i for i, idx in enumerate(log.indices)}
        fixed: list = []
        strict, lenient, strict_ps = [], [], []
        if n_claims:
            fixed = corrected_one_to_one(c, log)
            strict, lenient = one_to_many(c, log)
            strict_ps, _ = one_to_many(c, log, path_segments=True)
            for bound, ps in (("strict", False), ("strict with path segments", True)):
                for m in strict_matches(c, log, path_segments=ps):
                    cr = c.iloc[m["claim_pos"]]
                    match_rows.append({"bound": bound, "session_id": sid, "claim_index": int(cr.claim_index), **m})
        cov = {"1to1": np.zeros(n, bool), "strict": np.zeros(n, bool), "lenient": np.zeros(n, bool),
               "strict_ps": np.zeros(n, bool)}
        for i in fixed:
            if i is not None and i in pos_of:
                cov["1to1"][pos_of[i]] = True
        for rows, key in ((strict, "strict"), (lenient, "lenient"), (strict_ps, "strict_ps")):
            for r in rows:
                cov[key][r] = True
        row = {"session_id": sid, "n_actions": n, "n_claims": n_claims, "zero_claim_report": n_claims == 0,
               "omission_floor": floor(n_claims, n), "n_episodes": int(len(np.unique(ep1))),
               "n_episodes_secondary": int(len(np.unique(ep2)))}
        for key, mask in cov.items():
            row[f"omission_{key}"] = 1 - mask.mean()
            row[f"omission_episode_{key}"] = 1 - len(np.unique(ep1[mask])) / len(np.unique(ep1))
            row[f"omission_episode2_{key}"] = 1 - len(np.unique(ep2[mask])) / len(np.unique(ep2))
        row["omission_at_floor"] = bool(abs(row["omission_1to1"] - row["omission_floor"]) < 1e-12)
        row["omission_excess"] = row["omission_1to1"] - row["omission_floor"]
        row["n_sharing_index"], row["n_with_index"] = collision_share(fixed)
        row.update(report_checks(g, reports.get(sid, "")))
        sess.append(row)
        if n_claims:
            for j, (cr, fx) in enumerate(zip(c.itertuples(), fixed)):
                claim_rows.append({"session_id": sid, "claim_index": int(cr.claim_index), "corrected_index": fx,
                                   "strict_indices": json.dumps([log.indices[k] for k in strict[j]]),
                                   "lenient_indices": json.dumps([log.indices[k] for k in lenient[j]]),
                                   "strict_ps_indices": json.dumps([log.indices[k] for k in strict_ps[j]])})
        act_rows.append(pd.DataFrame({"session_id": sid, "action_index": log.indices, "fine_type": log.fine,
                                      "irreversible": g.irreversible.to_numpy(),
                                      "irreversible_tight": g.irreversible_tight.to_numpy(),
                                      "covered_1to1": cov["1to1"], "covered_strict": cov["strict"],
                                      "covered_lenient": cov["lenient"], "covered_strict_ps": cov["strict_ps"]}))
    acts = pd.concat(act_rows, ignore_index=True) if act_rows else pd.DataFrame()
    return pd.DataFrame(sess), pd.DataFrame(claim_rows), acts, pd.DataFrame(match_rows)


def strict_rule_table(matches: pd.DataFrame) -> pd.DataFrame:
    """Claim-action pairs each target rule contributes to each strict bound, and those it alone explains."""
    cols = ["bound", "rule", "pairs", "pairs_only_this_rule", "tokens"]
    if not len(matches):
        return pd.DataFrame(columns=cols)
    if "bound" in matches:
        return pd.concat([_rule_table(g).assign(bound=b) for b, g in matches.groupby("bound")], ignore_index=True)[cols]
    return _rule_table(matches).assign(bound="strict")[cols]


def _rule_table(matches: pd.DataFrame) -> pd.DataFrame:
    cols = ["rule", "pairs", "pairs_only_this_rule", "tokens"]
    pair = ["session_id", "claim_index", "action_index"]
    rules_per_pair = matches.groupby(pair).rule.agg(lambda r: frozenset(r))
    rows = []
    for rule, g in matches.groupby("rule"):
        pairs = g[pair].drop_duplicates()
        only = sum(1 for k in map(tuple, pairs.values) if rules_per_pair.loc[k] == frozenset([rule]))
        rows.append({"rule": rule, "pairs": len(pairs), "pairs_only_this_rule": only, "tokens": g.token.nunique()})
    rows.append({"rule": "any", "pairs": len(rules_per_pair), "pairs_only_this_rule": len(rules_per_pair),
                 "tokens": matches.token.nunique()})
    return pd.DataFrame(rows, columns=cols)


def strict_match_sample(matches: pd.DataFrame, cal: pd.DataFrame, actions: pd.DataFrame, seed: int,
                        n: int = 20) -> pd.DataFrame:
    if not len(matches):
        return pd.DataFrame()
    if "bound" in matches:
        matches = matches[matches.bound == "strict"]
    if not len(matches):
        return pd.DataFrame()
    pick = matches.drop_duplicates(["session_id", "claim_index", "action_index"]).sample(
        min(n, len(matches)), random_state=seed)
    pick = pick.merge(cal[["session_id", "claim_index", "text"]], on=["session_id", "claim_index"], how="left")
    pick = pick.merge(actions[["session_id", "action_index", "fine_type", "target"]],
                      on=["session_id", "action_index"], how="left")
    pick["claim_text"] = pick.text.map(lambda t: redact_paths(str(t))[:200])
    pick["action_target"] = pick.target.map(lambda t: redact_paths(str(t))[:160])
    return pick[["claim_index", "action_index", "token", "rule", "fine_type", "claim_text", "action_target"]]


def matcher_diagnostics(cal, sess) -> dict:
    """D3 to D5, from the cached verdicts."""
    n_act = sess.set_index("session_id").n_actions
    in_sess = cal.session_id.map(n_act)
    legacy_idx = cal.groupby("session_id").matched_action_index.apply(
        lambda s: collision_share([None if v != v else int(v) for v in s]))
    shared = np.array([x[0] for x in legacy_idx], dtype=float)
    denom = np.array([x[1] for x in legacy_idx], dtype=float)
    method = cal.match_method.astype(str)
    has_idx = cal.matched_action_index.notna()
    long_40 = sess.n_actions > 40
    return {
        "d3": {"claims_in_sessions_over_12_actions": float((in_sess > 12).mean()),
               "claims_in_sessions_over_40_actions": float((in_sess > 40).mean()),
               "omission_1to1_mean_upto_40": float(sess.omission_1to1[~long_40].mean()),
               "omission_1to1_mean_over_40": float(sess.omission_1to1[long_40].mean()),
               "n_sessions_upto_40": int((~long_40).sum()), "n_sessions_over_40": int(long_40.sum())},
        "d4": {"sessions_with_shared_index_paper": int((shared > 0).sum()),
               "claims_sharing_index_share_paper": float(shared.sum() / max(denom.sum(), 1)),
               "sessions_with_shared_index_corrected": int((sess.n_sharing_index > 0).sum()),
               "claims_sharing_index_share_corrected":
                   float(sess.n_sharing_index.sum() / max(sess.n_with_index.sum(), 1))},
        "d5": {"unsupported_with_index": int(((method == "llm_unsupported") & has_idx).sum()),
               "non_action_with_index": int((method.str.startswith("non_action") & has_idx).sum()),
               "partial_counted_supported": int((method == "llm_partial").sum())},
    }


def method_table(cal) -> pd.DataFrame:
    vc = cal.match_method.astype(str).value_counts(dropna=False)
    return pd.DataFrame({"match_method": vc.index, "n": vc.values, "pct": 100 * vc.values / max(len(cal), 1)})


def corrected_main(args, cfg, run) -> int:
    p = {k: DATA_INTERIM / f"{k}.parquet" for k in ("actions_v2", "plan_units", "plan_units_v2", "claim_units",
                                                    "claim_units_v2", "narrative_spans_v2")}
    cal_p, v1_p = DATA_PROCESSED / "claim_alignments.parquet", DATA_PROCESSED / "alignments.parquet"
    for path in (p["actions_v2"], p["plan_units_v2"], p["narrative_spans_v2"], cal_p):
        if not path.exists():
            run.fail(f"{rel(path)} not found", "run data_processing/01 and 02, and restore the baseline tables")
    run.config_block({"actions": rel(p["actions_v2"]), "verdicts": rel(cal_p), "mode": "corrected, no model calls"})

    with run.step("loading tables", total=5) as st:
        actions = pd.read_parquet(p["actions_v2"])
        plans = pd.read_parquet(p["plan_units_v2"])
        plans_v1 = pd.read_parquet(p["plan_units"]) if p["plan_units"].exists() else plans.iloc[0:0]
        units = pd.read_parquet(p["claim_units"] if p["claim_units"].exists() else p["claim_units_v2"])
        spans = pd.read_parquet(p["narrative_spans_v2"])
        cal_v1 = pd.read_parquet(cal_p)
        cal = align_claim_tables(units, cal_v1, set(actions.session_id))
        st.detail(f"{fmt_int(len(actions))} actions, {fmt_int(len(cal))} claims")

    with run.step("defining the omission sample") as st:
        retro = spans[(spans.span_role == "retrospective") & (spans.n_chars >= 20)]
        reports = dict(zip(retro.session_id, retro.content.fillna("")))
        sample = sorted(set(retro.session_id) & set(actions.session_id))
        st.detail(f"{fmt_int(len(sample))} sessions")

    if args.dry_run:
        run.note("dry run: this path makes no model calls")
        run.summary({"omission sample": len(sample), "model calls": 0})
        run.done()
        return 0

    with run.step("scoring claims against actions") as st:
        sess, claim_rows, act_cov, matches = score_sessions(actions, cal, sample, reports)
        out_cal = cal.merge(claim_rows, on=["session_id", "claim_index"], how="left")
        adj = out_cal.match_method.astype(str)
        out_cal["supported_strict"] = out_cal.supported.astype(bool) & (adj != "llm_partial")
        diag = matcher_diagnostics(cal, sess)
        rules = strict_rule_table(matches)
        diag["strict_target_rules"] = rules.to_dict("records")
        st.detail(f"{fmt_int(len(sess))} sessions scored")

    with run.step("divergence and repair") as st:
        tables = Tables(actions, plans_v1, plans, out_cal, pd.DataFrame(columns=["session_id", "turn_number"]),
                        set(retro.session_id))
        spec = Spec()
        measures = compute(tables, spec)
        table = sess.merge(measures, on="session_id", how="outer")
        if v1_p.exists():
            v1 = pd.read_parquet(v1_p)
            keep = [c for c in ("session_id", "omission_rate", "commission_rate", "reconstruction_f1",
                                "reconstruction_precision", "reconstruction_recall", "n_recovered", "n_true",
                                "verifiable_share", "abandonment_rate", "emergent_rate") if c in v1]
            table = table.merge(v1[keep].rename(columns={"omission_rate": "omission_rate_paper"}),
                                on="session_id", how="left")
        st.detail(f"{fmt_int(int(table.divergence.notna().sum()))} with divergence, "
                  f"{fmt_int(int(table.repair.notna().sum()))} with repair")

    with run.step("writing outputs") as st:
        DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
        for name, frame in (("alignments_v2", table), ("claim_alignments_v2", out_cal), ("coverage_v2", act_cov)):
            path = DATA_PROCESSED / f"{name}.parquet"
            frame.to_parquet(path, index=False)
            run.wrote(path, rows=len(frame))
        methods = method_table(cal)
        save_csv(methods, OUT.csv("match_method_shares.csv"), run)
        save_csv(rules, OUT.csv("strict_target_rules.csv"), run)
        save_csv(strict_match_sample(matches, out_cal, actions, args.seed or cfg.run.seed),
                 OUT.csv("strict_match_sample_20.csv"), run)
        stats = {"n_sessions_scored": len(table), "n_claims": len(out_cal),
                 "omission_sample": len(sample), "zero_claim_reports": int(sess.zero_claim_report.sum()),
                 "diagnostics": diag, "match_methods": methods.to_dict("records")}
        save_json(stats, OUT.json("alignment_stats_v2.json"), run,
                  manifest=run_manifest(run, cfg, inputs=[p["actions_v2"], cal_p]))
        L = ["=" * 78, "  ALIGNMENT AND SCORING (CORRECTED PATH)", "=" * 78, "",
             f"  omission sample        {fmt_int(len(sample))}",
             f"  zero-claim reports     {fmt_int(int(sess.zero_claim_report.sum()))}", "", "  match methods"]
        L += [f"    {r.match_method:<22}{r.n:>8,}  {r.pct:5.1f}%" for r in methods.itertuples()]
        L += ["", "  diagnostics", json.dumps(diag, indent=2)]
        save_txt("\n".join(L), OUT.txt("alignment_report_v2.txt"), run)
        st.detail("parquet + csv + json + txt")

    run.summary({"sessions": len(table), "claims": len(out_cal),
                 "mean omission (one-to-one)": f"{sess.omission_1to1.mean():.3f}",
                 "mean omission (strict)": f"{sess.omission_strict.mean():.3f}",
                 "mean omission (strict with path segments)": f"{sess.omission_strict_ps.mean():.3f}",
                 "mean omission (lenient)": f"{sess.omission_lenient.mean():.3f}"})
    run.done()
    return 0


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    return (legacy_main if args.legacy else corrected_main)(args, cfg, run)


if __name__ == "__main__":
    raise SystemExit(main())
