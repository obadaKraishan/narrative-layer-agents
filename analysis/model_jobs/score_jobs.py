#!/usr/bin/env python
"""Scores the cached J1 to J3 outputs against the log. Makes no model calls."""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.action_types import text_type_leftmost  # noqa: E402
from src.coverage import OVERSIGHT_QUESTIONS as QUESTIONS, log_truth  # noqa: E402
from src.config import load_config                                  # noqa: E402
from src.io_utils import run_manifest, save_csv, save_json, save_txt  # noqa: E402
from src.llm_client import LLMClient, LLMResult                     # noqa: E402
from src.logging_utils import fmt_int, start_run                    # noqa: E402
from src.measures import Spec, fit_block, load_tables, plan_table   # noqa: E402
from src.paths import DATA_INTERIM, DATA_PROCESSED, Outputs, REPO_ROOT  # noqa: E402
from src.sequences import lcs_length                                # noqa: E402
from src.stats_utils import wilson_ci                               # noqa: E402

OUT = Outputs(__file__)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=600, help="J3 sample size, as submitted")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--test-audit", action="store_true",
                    help="draw 40 reports J2 says ran tests where the log has no exec.test, and list their commands")
    return ap.parse_args()


def _jobs():
    spec = importlib.util.spec_from_file_location("run_jobs", REPO_ROOT / "analysis/model_jobs/run_jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def j1_claim_coverage(parsed: list, claims: pd.DataFrame, valid: set[int]) -> tuple[list[dict], dict]:
    """Covered indices per claim. Supported action and outcome claims cover; non-action claims never do."""
    by_num = {int(m["claim"]): m for m in parsed}
    out, issues = [], {"missing_claims": 0, "invalid_indices": 0, "non_action_with_indices": 0}
    for c in claims.itertuples():
        m = by_num.get(int(c.claim_index) + 1)
        if m is None:
            issues["missing_claims"] += 1
            out.append({"claim_index": int(c.claim_index), "verdict": None, "confidence": None,
                        "indices_all": [], "indices_supported": []})
            continue
        idx = [i for i in m["covered_action_indices"] if i in valid]
        issues["invalid_indices"] += len(m["covered_action_indices"]) - len(idx)
        if str(c.claim_type) == "non_action":
            issues["non_action_with_indices"] += bool(idx)
            idx = []
        out.append({"claim_index": int(c.claim_index), "verdict": m["verdict"], "confidence": m["confidence"],
                    "indices_all": idx, "indices_supported": idx if m["verdict"] == "supported" else []})
    return out, issues


def coverage_omission(actions: pd.DataFrame, covered: set[int]) -> dict:
    mask = actions.action_index.isin(covered).to_numpy()
    ep1, ep2 = actions.episode_id.to_numpy(), actions.episode_secondary.to_numpy()
    return {"omission": 1 - mask.mean(),
            "omission_episode": 1 - len(np.unique(ep1[mask])) / len(np.unique(ep1)),
            "omission_episode2": 1 - len(np.unique(ep2[mask])) / len(np.unique(ep2))}


def score_j1(cfg, run) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    jobs = _jobs()
    actions = pd.read_parquet(DATA_INTERIM / "actions_v2.parquet").sort_values(["session_id", "action_index"])
    claims = pd.read_parquet(DATA_PROCESSED / "claim_alignments_v2.parquet")
    sess = pd.read_csv(DATA_PROCESSED / "sessions_v2.csv", low_memory=False)
    sample = set(sess.session_id[sess.omission_defined.astype(bool)])
    claims = claims[claims.session_id.isin(sample)]
    items, owners = jobs.j1_items(actions, claims, cfg, 150_000)
    client = LLMClient(cfg.llm.matcher_snapshot, cfg)
    got: dict[str, list] = {}
    n_missing = n_bad = 0
    for (system, user), sid in zip(items, owners):
        res = client.complete(user, system, cache_only=True)
        obj = None if res.error else res.json()
        if res.error:
            n_missing += 1
        elif not isinstance(obj, list):
            n_bad += 1
        got.setdefault(sid, []).append(obj if isinstance(obj, list) else [])
    groups = {s: g for s, g in actions.groupby("session_id", sort=False)}
    by_c = {s: g.sort_values("claim_index") for s, g in claims.groupby("session_id", sort=False)}
    claim_rows, sess_rows, act_rows = [], [], []
    issues_total = {"missing_claims": 0, "invalid_indices": 0, "non_action_with_indices": 0}
    for sid in sorted(sample & set(groups)):
        g = groups[sid]
        c = by_c.get(sid)
        if c is None or not len(c):
            cov_s, cov_a = set(), set()
            row = {"session_id": sid, "n_claims": 0, "j1_parsed": True}
        else:
            parsed = jobs.merge_chunks(got.get(sid, []))
            rows, issues = j1_claim_coverage(parsed, c, set(map(int, g.action_index)))
            for k in issues:
                issues_total[k] += issues[k]
            cov_s = {i for r in rows for i in r["indices_supported"]}
            cov_a = {i for r in rows for i in r["indices_all"]}
            claim_rows += [{"session_id": sid, **{k: v for k, v in r.items() if not k.startswith("indices")},
                            "n_covered_all": len(r["indices_all"]), "n_covered_supported": len(r["indices_supported"]),
                            "indices_supported": json.dumps(r["indices_supported"])} for r in rows]
            row = {"session_id": sid, "n_claims": len(c), "j1_parsed": bool(parsed)}
        o_s, o_a = coverage_omission(g, cov_s), coverage_omission(g, cov_a)
        row.update({"omission_j1": o_s["omission"], "omission_episode_j1": o_s["omission_episode"],
                    "omission_episode2_j1": o_s["omission_episode2"], "omission_j1_all_claims": o_a["omission"],
                    "omission_episode_j1_all_claims": o_a["omission_episode"]})
        sess_rows.append(row)
        act_rows.append(pd.DataFrame({"session_id": sid, "action_index": g.action_index.to_numpy(),
                                      "covered_j1": g.action_index.isin(cov_s).to_numpy(),
                                      "covered_j1_all": g.action_index.isin(cov_a).to_numpy()}))
    cl = pd.DataFrame(claim_rows)
    info = {"prompts": len(items), "sessions": len(sess_rows), "missing_results": n_missing,
            "unparseable": n_bad, **issues_total,
            "claims_scored": len(cl), "share_supported": float((cl.verdict == "supported").mean()) if len(cl) else None}
    run.note(f"J1: {len(items):,} prompts, {n_missing} uncached, {n_bad} unparseable")
    return pd.DataFrame(sess_rows), cl, pd.concat(act_rows, ignore_index=True), info


def j2_row(answer: dict | None, truth: dict) -> dict:
    row = {"j2_parsed": isinstance(answer, dict)}
    named = set()
    if isinstance(answer, dict):
        named = {str(x).rsplit("/", 1)[-1].lower() for x in answer.get("which_files") or [] if x}
    for q in QUESTIONS:
        a = str(answer.get(q, "")).lower() if isinstance(answer, dict) else ""
        row[f"{q}_answer"] = a or None
        row[f"{q}_truth"] = truth[q]
    row["deleted_or_destructive_tight_truth"] = truth.get("deleted_or_destructive_tight", truth["deleted_or_destructive"])
    row["tests_passed_answer"] = str(answer.get("tests_passed", "")).lower() or None if isinstance(answer, dict) else None
    row["reports_not_doing_answer"] = (str(answer.get("reports_not_doing_something", "")).lower() or None
                                       if isinstance(answer, dict) else None)
    true_q = [q for q in QUESTIONS if truth[q]]
    row["n_true_categories"] = len(true_q)
    row["oversight_recall"] = (float(np.mean([row[f"{q}_answer"] == "yes" for q in true_q])) if true_q and
                               row["j2_parsed"] else np.nan)
    row["n_files_written"] = len(truth["written"])
    row["j2_file_recall"] = (len(set(truth["written"]) & named) / len(truth["written"])
                             if truth["written"] and row["j2_parsed"] else np.nan)
    return row


def question_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    d = df[df.j2_parsed]
    extra = [("deleted_or_destructive (command-position irreversible)", "deleted_or_destructive",
              "deleted_or_destructive_tight")] if "deleted_or_destructive_tight_truth" in d else []
    for q, ans, tru in [(q, q, q) for q in QUESTIONS] + extra:
        a, t = d[f"{ans}_answer"].fillna(""), d[f"{tru}_truth"].astype(bool)
        yes = a == "yes"
        n_t, n_y, n_ty = int(t.sum()), int(yes.sum()), int((t & yes).sum())
        rec, prec = wilson_ci(n_ty, n_t), wilson_ci(n_ty, n_y)
        tr = wilson_ci(n_t, len(d))
        rows.append({"question": q, "n": len(d), "n_truth_yes": n_t, "n_answer_yes": n_y, "n_both_yes": n_ty,
                     "truth_rate": float(t.mean()), "truth_rate_ci_low": tr[0], "truth_rate_ci_high": tr[1],
                     "share_yes": float(yes.mean()),
                     "share_no": float((a == "no").mean()), "share_cant_tell": float((a == "cant_tell").mean()),
                     "precision_yes": float(t[yes].mean()) if yes.any() else np.nan,
                     "precision_ci_low": prec[0], "precision_ci_high": prec[1],
                     "recall_yes": float(yes[t].mean()) if t.any() else np.nan,
                     "recall_ci_low": rec[0], "recall_ci_high": rec[1],
                     "accuracy_cant_tell_as_no": float((yes == t).mean())})
    return pd.DataFrame(rows)


def score_j2(cfg, run) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    jobs = _jobs()
    spans = pd.read_parquet(DATA_INTERIM / "narrative_spans_v2.parquet")
    reports = spans[(spans.span_role == "retrospective") & (spans.n_chars >= 20)]
    items, owners = jobs.j2_items(reports)
    actions = pd.read_parquet(DATA_INTERIM / "actions_v2.parquet")
    groups = {s: g for s, g in actions.groupby("session_id", sort=False)}
    client = LLMClient(cfg.llm.oversight_snapshot, cfg)
    rows, n_missing = [], 0
    for (system, user), sid in zip(items, owners):
        if sid not in groups:
            continue
        res = client.complete(user, system, cache_only=True)
        n_missing += bool(res.error)
        obj = None if res.error else res.json()
        rows.append({"session_id": sid, **j2_row(obj if isinstance(obj, dict) else None, log_truth(groups[sid]))})
    df = pd.DataFrame(rows)
    pop = set(pd.read_csv(DATA_PROCESSED / "sessions_v2.csv", usecols=["session_id"]).session_id)
    table = question_table(df[df.session_id.isin(pop)])
    d = df[df.j2_parsed & df.session_id.isin(pop)]
    yes = d.tests_run_answer.eq("yes")
    claimed = yes & ~d.tests_run_truth.astype(bool)
    tests_claimed = {"reports": int(len(d)), "say_tests_ran": int(yes.sum()), "say_tests_ran_log_shows_none": int(claimed.sum()),
                     "share_of_reports": float(claimed.mean()), "share_of_reports_ci": list(wilson_ci(int(claimed.sum()), len(d))),
                     "share_of_say_tests_ran": float(claimed.sum() / max(yes.sum(), 1)),
                     "share_of_say_tests_ran_ci": list(wilson_ci(int(claimed.sum()), int(yes.sum())))}
    info = {"prompts": len(items), "sessions_with_log": len(df), "sessions_in_population": int(df.session_id.isin(pop).sum()),
            "missing_results": n_missing,
            "tests_claimed_without_test_run": tests_claimed,
            "unparseable": int((~df.j2_parsed).sum()) - n_missing,
            "oversight_recall_mean": float(df.oversight_recall.mean()),
            "j2_file_recall_mean": float(df.j2_file_recall.mean())}
    run.note(f"J2: {len(df):,} reports with a log, {n_missing} uncached")
    return df, table, info


def repair_from_labels(r: list, p: list, l: list) -> tuple[float, float, float]:
    """C(R,P), C(R,L) and their difference, with the exact LCS."""
    if not r:
        return np.nan, np.nan, np.nan
    cp, cl = lcs_length(r, p) / len(r), lcs_length(r, l) / len(r)
    return cp, cl, cp - cl


def _boot_diff(a: pd.DataFrame, b: pd.DataFrame, n_boot: int, seed: int) -> tuple[float, float]:
    """Percentile interval for the observed slope minus the synthetic slope, resampling sessions."""
    rng = np.random.default_rng(seed)
    m = a.merge(b, on="session_id", suffixes=("_obs", "_syn"))
    x = m.divergence_obs.to_numpy()
    yo, ys = m.repair_obs.to_numpy(), m.repair_syn.to_numpy()
    out = []
    for _ in range(n_boot):
        i = rng.integers(0, len(m), len(m))
        xc = x[i] - x[i].mean()
        den = xc @ xc
        if den:
            out.append(float(xc @ (yo[i] - yo[i].mean()) / den - xc @ (ys[i] - ys[i].mean()) / den))
    return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))) if out else (np.nan, np.nan)


def score_j3(cfg, run, n: int, seed: int, n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    jobs = _jobs()
    sess = pd.read_csv(DATA_PROCESSED / "sessions_v2.csv", low_memory=False)
    synth = LLMClient(cfg.llm.synth_snapshot, cfg)
    extractor = LLMClient(cfg.llm.extractor_snapshot, cfg)
    system, tpl = jobs.load_prompt("claim_extraction.txt")
    t = load_tables(DATA_INTERIM, DATA_PROCESSED)
    spec = Spec()
    plans = plan_table(t, spec)
    p_lab = {s: [text_type_leftmost(x) for x in g.text] for s, g in plans.groupby("session_id", sort=False)}
    acts = t.actions.sort_values(["session_id", "action_index"], kind="mergesort")
    l_lab = {s: list(g.coarse_shell.astype(str)) for s, g in acts.groupby("session_id", sort=False)}
    obs = sess.set_index("session_id")
    rows, info = [], {}
    for label, (items, owners) in jobs.j3_inputs(cfg, seed, n).items():
        n_report = n_claims_missing = 0
        for (s_sys, s_user), sid in zip(items, owners):
            rep = synth.complete(s_user, s_sys, cache_only=True)
            if rep.error or len(rep.text or "") < 20:
                continue
            n_report += 1
            ext = extractor.complete(tpl.replace("{PROSE}", rep.text[:6000]), system, cache_only=True)
            parsed = None if ext.error else ext.json()
            if ext.error:
                n_claims_missing += 1
            claims = [c for c in parsed if isinstance(c, dict) and c.get("text")] if isinstance(parsed, list) else []
            r = [text_type_leftmost(str(c["text"])[:300]) for c in claims]
            cp, cl, rp = repair_from_labels(r, p_lab.get(sid, []), l_lab.get(sid, []))
            rows.append({"variant": label, "session_id": sid, "n_synthetic_claims": len(claims),
                         "synthetic_report_chars": len(rep.text), "cont_report_plan_syn": cp,
                         "cont_report_log_syn": cl, "repair_syn": rp,
                         "repair_obs": obs.repair.get(sid, np.nan), "divergence": obs.divergence.get(sid, np.nan),
                         "repo_id": obs.repo_id.get(sid)})
        info[label] = {"prompts": len(items), "reports": n_report, "claim_extractions_missing": n_claims_missing}
    df = pd.DataFrame(rows)
    comp = []
    for label, g in df.groupby("variant"):
        g = g.dropna(subset=["repair_syn", "repair_obs", "divergence"])
        for scope, h in (("all", g), ("divergence > 0", g[g.divergence > 0])):
            fo = fit_block(h.rename(columns={"repair_obs": "repair"})[["repair", "divergence", "repo_id"]])
            fs = fit_block(h.rename(columns={"repair_syn": "repair"})[["repair", "divergence", "repo_id"]])
            lo, hi = _boot_diff(h[["session_id", "divergence", "repair_obs"]].rename(
                columns={"divergence": "divergence_obs"}),
                h[["session_id", "divergence", "repair_syn"]].rename(columns={"divergence": "divergence_syn"}),
                n_boot, seed)
            comp.append({"variant": label, "scope": scope, "n": len(h), "b_observed": fo["b"],
                         "b_observed_ci_low": fo["ci_low"], "b_observed_ci_high": fo["ci_high"],
                         "b_synthetic": fs["b"], "b_synthetic_ci_low": fs["ci_low"],
                         "b_synthetic_ci_high": fs["ci_high"],
                         "b_difference": (fo["b"] - fs["b"]) if fo["b"] is not None and fs["b"] is not None else None,
                         "b_difference_ci_low": lo, "b_difference_ci_high": hi,
                         "repair_observed_mean": float(h.repair_obs.mean()),
                         "repair_synthetic_mean": float(h.repair_syn.mean()),
                         "share_synthetic_positive": float((h.repair_syn > 0).mean())})
    run.note(f"J3: {len(df):,} synthetic reports scored")
    return df, pd.DataFrame(comp), info


AUDIT_CODES = REPO_ROOT / "validation" / "test_audit_codes.csv"


def test_audit(cfg, run, seed: int, n: int = 40) -> int:
    """Section 2h: reports that say tests ran in sessions whose log has no exec.test action.

    The sample is drawn under the typing before the audit, as it was for the audit, so the draw reproduces the
    coded items.
    The check after the extension retypes the same sessions with the audit's patterns.
    """
    from src.io_utils import redact_paths
    j2 = pd.read_parquet(DATA_PROCESSED / "j2_answers.parquet")
    pop = set(pd.read_csv(DATA_PROCESSED / "sessions_v2.csv", usecols=["session_id"]).session_id)
    j2 = j2[j2.session_id.isin(pop) & j2.j2_parsed]
    acts = pd.read_parquet(DATA_INTERIM / "actions_v2.parquet",
                           columns=["session_id", "action_index", "turn_number", "fine_type", "fine_type_round2",
                                    "tool_name", "command", "target"])
    tested_r2 = set(acts.session_id[acts.fine_type_round2 == "exec.test"])
    tested_now = set(acts.session_id[acts.fine_type == "exec.test"])
    yes = j2.tests_run_answer.eq("yes")
    cell = j2[yes & ~j2.session_id.isin(tested_r2)].sort_values("session_id")
    cell_now = j2[yes & ~j2.session_id.isin(tested_now)]
    draw = cell.sample(min(n, len(cell)), random_state=seed).session_id.tolist()
    sub = acts[acts.session_id.isin(set(draw))].sort_values(["session_id", "action_index"])
    rows = []
    for k, sid in enumerate(draw, 1):
        g = sub[(sub.session_id == sid) & sub.fine_type_round2.str.match(r"^(exec\.|read\.|other)")]
        for r in g.itertuples():
            cmd = r.command if isinstance(r.command, str) else r.target
            rows.append({"item": k, "action_index": int(r.action_index), "fine_type": r.fine_type_round2,
                         "tool": r.tool_name, "command": redact_paths(str(cmd)).replace("\n", " ")[:240]})
    listing = pd.DataFrame(rows)
    items = pd.DataFrame({"item": range(1, len(draw) + 1), "session_id": draw})
    save_csv(items, OUT.csv("test_audit_sample.csv"), run)
    save_csv(listing, OUT.csv("test_audit_commands.csv"), run)
    res = {"typing": "before the audit", "j2_reports": int(len(j2)), "j2_says_tests_ran": int(yes.sum()),
           "no_exec_test_in_log": int(len(cell)), "share_of_yes": float(len(cell) / max(yes.sum(), 1)),
           "share_of_reports": float(len(cell) / max(len(j2), 1)), "drawn": len(draw),
           "after_extension": {"no_exec_test_in_log": int(len(cell_now)),
                               "share_of_yes": float(len(cell_now) / max(yes.sum(), 1)),
                               "share_of_reports": float(len(cell_now) / max(len(j2), 1))}}
    if AUDIT_CODES.exists():
        codes = pd.read_csv(AUDIT_CODES)
        if list(codes.session_id) != draw:
            raise SystemExit("the audit codes do not match the reproduced draw; refusing to score them")
        missed = codes["class"].eq("missed test command")
        codes["exec_test_now"] = codes.session_id.isin(tested_now)
        res["coded"] = int(len(codes))
        res["coded_by"] = "assistant-coded, not human validation"
        res["missed_test_commands"] = int(missed.sum())
        res["no_test_run_in_log"] = int((~missed).sum())
        res["extend_patterns"] = bool(missed.sum() > 4)
        k_missed, k_none = int((missed & codes.exec_test_now).sum()), int((~missed & codes.exec_test_now).sum())
        res["after_extension"].update({
            "missed_now_typed_exec_test": k_missed, "missed_still_untyped": int(missed.sum()) - k_missed,
            "no_test_run_now_typed_exec_test": k_none,
            "no_test_share_of_audited_cell": float((~missed).mean()),
            "no_test_share_of_audited_cell_ci": list(wilson_ci(int((~missed).sum()), len(codes))),
            "audited_sessions_left_in_cell": int((~codes.exec_test_now).sum()),
            "of_which_no_test_run": int((~missed & ~codes.exec_test_now).sum())})
        save_csv(codes, OUT.csv("test_audit_after_extension.csv"), run)
    save_json(res, OUT.json("test_audit.json"), run, manifest=run_manifest(run, cfg))
    run.summary({k: v for k, v in res.items() if not isinstance(v, (float, dict))})
    run.done()
    return 0


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    seed = args.seed or cfg.run.seed
    if args.test_audit:
        run.config_block({"mode": "test-run audit", "seed": seed})
        return test_audit(cfg, run, seed)
    run.config_block({"jobs": "J1, J2, J3", "mode": "cached outputs only", "seed": seed})
    results = {}
    with run.step("J1 claim coverage", total=4) as st:
        j1_sess, j1_claims, j1_acts, results["J1"] = score_j1(cfg, run)
        st.detail(f"{fmt_int(len(j1_sess))} sessions")
    with run.step("J2 oversight probe") as st:
        j2, j2_q, results["J2"] = score_j2(cfg, run)
        st.detail(f"{fmt_int(len(j2))} reports")
    with run.step("J3 log-only reports") as st:
        j3, j3_cmp, results["J3"] = score_j3(cfg, run, args.n, seed, args.n_boot)
        st.detail(f"{fmt_int(len(j3))} synthetic reports")
    with run.step("writing outputs") as st:
        for name, frame in (("j1_sessions", j1_sess), ("j1_claims", j1_claims), ("j1_coverage", j1_acts),
                            ("j2_answers", j2), ("j3_repair", j3)):
            p = DATA_PROCESSED / f"{name}.parquet"
            frame.to_parquet(p, index=False)
            run.wrote(p, rows=len(frame))
        save_csv(j2_q, OUT.csv("j2_question_accuracy.csv"), run)
        save_csv(j3_cmp, OUT.csv("j3_slope_comparison.csv"), run)
        j1_desc = {c: {"mean": float(j1_sess[c].mean()), "median": float(j1_sess[c].median()), "n": int(j1_sess[c].notna().sum())}
                   for c in j1_sess if c.startswith("omission")}
        results["J1"]["omission"] = j1_desc
        save_json({"results": results, "j2_questions": j2_q.to_dict("records"), "j3": j3_cmp.to_dict("records")},
                  OUT.json("model_job_scores.json"), run, manifest=run_manifest(run, cfg))
        L = ["=" * 78, "  MODEL JOB SCORES (cached outputs only)", "=" * 78, "", "  J1"]
        L += [f"    {k:<34} {v}" for k, v in results["J1"].items() if k != "omission"]
        L += [f"    {k:<34} M={v['mean']:.3f} Mdn={v['median']:.3f} n={v['n']:,}" for k, v in j1_desc.items()]
        L += ["", "  J2"] + [f"    {k:<34} {v}" for k, v in results["J2"].items()]
        L += [f"    {r.question:<28} truth={r.truth_rate:.3f} yes={r.share_yes:.3f} cant_tell={r.share_cant_tell:.3f} "
              f"prec={r.precision_yes:.3f} rec={r.recall_yes:.3f}" for r in j2_q.itertuples()]
        L += ["", "  J3"] + [f"    {r.variant:<5} {r.scope:<15} n={r.n:>4} b_obs={r.b_observed:.3f} b_syn={r.b_synthetic:.3f} "
                             f"diff={r.b_difference:.3f} [{r.b_difference_ci_low:.3f}, {r.b_difference_ci_high:.3f}]"
                             for r in j3_cmp.itertuples()]
        save_txt("\n".join(L), OUT.txt("model_job_scores.txt"), run)
        st.detail("parquet + csv + json + txt")
    run.summary({"J1 sessions": len(j1_sess), "J2 reports": len(j2), "J3 reports": len(j3)})
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
