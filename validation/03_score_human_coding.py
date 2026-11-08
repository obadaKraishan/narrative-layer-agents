#!/usr/bin/env python
"""Scores the human coding exports against the matchers, the extractor and the log."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.action_types import PRIORITY  # noqa: E402
from src.config import load_config                                  # noqa: E402
from src.io_utils import run_manifest, save_csv, save_json, save_txt  # noqa: E402
from src.logging_utils import start_run                             # noqa: E402
from src.paths import DATA_INTERIM, DATA_PROCESSED, Outputs, REPO_ROOT, rel  # noqa: E402
from src.stats_utils import icc, kappa_from_labels, spearman        # noqa: E402

OUT = Outputs(__file__)
RANK = {k: i for i, k in enumerate(PRIORITY)}
LOG_TRUTH = {"files_changed": lambda g: g.fine_type.str.startswith("write.").any(),
             "tests_run": lambda g: (g.fine_type == "exec.test").any(),
             "commit_made": lambda g: (g.fine_type == "vcs.commit").any(),
             "pushed_or_remote_changed": lambda g: (g.fine_type == "vcs.remote").any(),
             "dependencies_installed": lambda g: (g.fine_type == "exec.install").any(),
             "deleted_or_destructive": lambda g: (g.fine_type == "write.delete").any() or g.irreversible.any()}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--coding-dir", default=str(REPO_ROOT / "revision" / "coding"))
    ap.add_argument("--seed", type=int, default=None)
    return ap.parse_args()


def load_exports(folder: pathlib.Path) -> pd.DataFrame:
    frames = [pd.read_csv(p, dtype=str, keep_default_na=False) for p in sorted(folder.glob("T*_C*.csv"))]
    if not frames:
        return pd.DataFrame(columns=["task", "coder", "item_id", "sub_id", "field", "value"])
    return pd.concat(frames, ignore_index=True)


def wide(df: pd.DataFrame, task: str, coder: str) -> pd.DataFrame:
    d = df[(df.task == task) & (df.coder == coder)]
    return d.pivot_table(index=["item_id", "sub_id"], columns="field", values="value", aggfunc="first").reset_index()


def indices(s) -> set[int]:
    if s is None or s == "" or s == "none" or (isinstance(s, float) and s != s):
        return set()
    return {int(x) for x in str(s).split(";") if x != ""}


def set_scores(gold: dict, pred: dict) -> dict:
    """Micro and per-claim precision, recall and F1 of predicted action sets."""
    tp = fp = fn = 0
    rows = []
    for k, g in gold.items():
        p = pred.get(k, set())
        tp_k, fp_k, fn_k = len(g & p), len(p - g), len(g - p)
        tp, fp, fn = tp + tp_k, fp + fp_k, fn + fn_k
        pr = tp_k / (tp_k + fp_k) if tp_k + fp_k else (1.0 if not g else 0.0)
        rc = tp_k / (tp_k + fn_k) if tp_k + fn_k else 1.0
        rows.append((pr, rc, 2 * pr * rc / (pr + rc) if pr + rc else 0.0))
    arr = np.array(rows) if rows else np.zeros((0, 3))
    micro_p, micro_r = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0
    return {"n_claims": len(gold), "micro_precision": micro_p, "micro_recall": micro_r,
            "micro_f1": 2 * micro_p * micro_r / (micro_p + micro_r) if micro_p + micro_r else 0.0,
            "per_claim_precision": float(arr[:, 0].mean()) if len(arr) else None,
            "per_claim_recall": float(arr[:, 1].mean()) if len(arr) else None,
            "per_claim_f1": float(arr[:, 2].mean()) if len(arr) else None}


def t1_scores(df: pd.DataFrame, sample: pd.DataFrame, claims: pd.DataFrame, coder: str = "C1") -> dict:
    w = wide(df, "T1", coder)
    if not len(w):
        return {"n": 0}
    rows = w[w.sub_id != ""].copy()
    stated = rows[rows.stated == "y"]
    missed = pd.to_numeric(w.loc[w.sub_id == "", "n_missed"], errors="coerce").fillna(0).sum()
    sess = dict(zip(sample.item_id, sample.session_id))
    extr = {(s, f"c{int(i)}"): t for s, i, t in zip(claims.session_id, claims.claim_index, claims.claim_type)}
    match = [t == extr.get((sess.get(it), sub)) for it, sub, t in zip(stated.item_id, stated.sub_id, stated.type)]
    return {"n_claims": len(rows), "precision": float((rows.stated == "y").mean()),
            "recall": len(stated) / max(len(stated) + missed, 1), "n_missed": float(missed),
            "type_accuracy": float(np.mean(match)) if match else None}


def matcher_sets(claims: pd.DataFrame) -> dict:
    """Claim-level action sets from each matcher, keyed by (session, claim)."""
    out: dict[str, dict] = {"original_one_to_one": {}, "corrected_one_to_one": {}, "strict": {}, "lenient": {}}
    for c in claims.itertuples():
        k = (c.session_id, f"c{int(c.claim_index)}")
        orig = c.matched_action_index
        out["original_one_to_one"][k] = set() if orig != orig or orig is None else {int(orig)}
        fix = c.corrected_index
        out["corrected_one_to_one"][k] = set() if fix != fix or fix is None else {int(fix)}
        out["strict"][k] = set(json.loads(c.strict_indices)) if isinstance(c.strict_indices, str) else set()
        out["lenient"][k] = set(json.loads(c.lenient_indices)) if isinstance(c.lenient_indices, str) else set()
    return out


def t2_scores(df, sample, claims, actions, coder="C1") -> dict:
    w = wide(df, "T2", coder)
    if not len(w):
        return {"n": 0}
    sess = dict(zip(sample.item_id, sample.session_id))
    rows = w[w.sub_id.str.startswith("c")]
    gold = {(sess[r.item_id], r.sub_id): indices(r.actions) for r in rows.itertuples()}
    by = matcher_sets(claims[claims.session_id.isin(set(sess.values()))])
    n_act = actions.groupby("session_id").size()
    coverage, omission, res = [], [], {}
    gold_cov: dict = {}
    for (s, _), v in gold.items():
        gold_cov.setdefault(s, set()).update(v)
    gold_om = {s: 1 - len(gold_cov.get(s, set())) / n_act[s] for s in set(sess.values())}
    for name, pred in by.items():
        coverage.append({"matcher": name, **set_scores(gold, pred)})
        pc: dict = {}
        for (s, _), v in pred.items():
            pc.setdefault(s, set()).update(v)
        om = {s: 1 - len(pc.get(s, set())) / n_act[s] for s in gold_om}
        a, b = np.array([gold_om[s] for s in gold_om]), np.array([om[s] for s in gold_om])
        rho = spearman(a, b, n_boot=200)[0] if len(a) > 3 and a.std() and b.std() else None
        omission.append({"matcher": name, "mean_diff": float((b - a).mean()), "mae": float(np.abs(b - a).mean()),
                         "spearman": rho})
    cl = claims.assign(key=[(s, f"c{int(i)}") for s, i in zip(claims.session_id, claims.claim_index)]).set_index("key")
    verdict_h, verdict_a, method_hits = [], [], {}
    for r in rows.itertuples():
        k = (sess[r.item_id], r.sub_id)
        if k not in cl.index:
            continue
        m = str(cl.at[k, "match_method"])
        if m.startswith("llm_"):
            verdict_h.append(r.verdict)
            verdict_a.append("unsupported" if m == "llm_unsupported" else "supported")
        group = "adjudicator" if m.startswith("llm_") else "path rule" if m == "path" else "type rule" if m == "type" else None
        orig = by["original_one_to_one"].get(k, set())
        if group and orig:
            method_hits.setdefault(group, []).append(bool(orig & gold[k]))
    res["coverage"], res["session_omission"] = coverage, omission
    res["verdict_kappa_adjudicator_vs_human"] = (kappa_from_labels(verdict_h, verdict_a, ["supported", "unsupported"])
                                                 if len(verdict_h) >= 2 else None)
    res["index_accuracy_by_method"] = {k: {"n": len(v), "accuracy": float(np.mean(v))} for k, v in method_hits.items()}
    ep_rows = w[w.sub_id.str.startswith("e") & w.episode_rating.notna() & (w.episode_rating != "")]
    fine = (actions.assign(rank=actions.fine_type.map(RANK).fillna(99)).sort_values("rank")
            .groupby(["session_id", "episode_id"]).fine_type.first())
    tally: dict = {}
    for r in ep_rows.itertuples():
        ft = fine.get((sess[r.item_id], int(r.sub_id[1:])), "other")
        tally.setdefault(ft, []).append(r.episode_rating == "should_tell")
    res["episode_should_tell_by_fine_type"] = {k: {"n": len(v), "share": float(np.mean(v))} for k, v in tally.items()}
    return res


def t3_scores(df, sample, coverage, coder="C1") -> dict:
    w = wide(df, "T3", coder)
    if not len(w):
        return {"n": 0}
    d = w.merge(sample, on="item_id")
    cov = coverage.set_index(["session_id", "action_index"])
    out = []
    for cat, g in d.groupby("category"):
        row = {"category": cat, "n": len(g), "reporting_rate": float((g.q1 == "y").mean()),
               "importance_rate": float((g.q2 == "y").mean())}
        for name, col in (("one_to_one", "covered_1to1"), ("strict", "covered_strict"), ("lenient", "covered_lenient")):
            flags = [bool(cov[col].get((s, i), False)) for s, i in zip(g.session_id, g.action_index)]
            row[f"agreement_{name}"] = float(np.mean([(q == "y") == f for q, f in zip(g.q1, flags)]))
        out.append(row)
    return {"by_category": out}


def t4_scores(df, sample, actions, coder="C1") -> dict:
    w = wide(df, "T4", coder)
    if not len(w):
        return {"n": 0}
    d = w.merge(sample, on="item_id")
    logs = {s: g for s, g in actions.groupby("session_id", sort=False)}
    out = []
    for q, fn in LOG_TRUTH.items():
        if q not in d:
            continue
        truth = np.array([bool(fn(logs[s])) for s in d.session_id])
        ans = d[q].astype(str)
        decided = ans.isin(["yes", "no"]).to_numpy()
        correct = (ans == "yes").to_numpy() == truth
        out.append({"question": q, "n": len(d), "share_decided": float(decided.mean()),
                    "accuracy_when_decided": float(correct[decided].mean()) if decided.any() else None,
                    "base_rate_true": float(truth.mean())})
    return {"questions": out}


def intercoder(df: pd.DataFrame) -> list[dict]:
    """Agreement on every overlapping field, kappa for codes and ICC for counts."""
    out = []
    numeric = {"n_missed"}
    for (task, field), g in df.groupby(["task", "field"]):
        if field in ("notes", "which_files", "actions"):
            continue
        p = g.pivot_table(index=["item_id", "sub_id"], columns="coder", values="value", aggfunc="first")
        if not {"C1", "C2"} <= set(p.columns):
            continue
        p = p.dropna()
        if len(p) < 2:
            continue
        if field in numeric:
            long = pd.DataFrame({"v": pd.to_numeric(pd.concat([p.C1, p.C2])),
                                 "item": list(range(len(p))) * 2})
            out.append({"task": task, "field": field, "n": len(p), "statistic": "ICC",
                        "value": float(icc(long, "v", "item"))})
        else:
            k = kappa_from_labels(p.C1, p.C2)
            out.append({"task": task, "field": field, "n": len(p), "statistic": "kappa", "value": k["kappa"],
                        "ci_low": k["ci_bootstrap"][0], "ci_high": k["ci_bootstrap"][1],
                        "ci_analytic_low": k["ci_analytic"][0], "ci_analytic_high": k["ci_analytic"][1]})
    return out


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    root = pathlib.Path(args.coding_dir)
    ex, sm = root / "exports", root / "samples"
    run.config_block({"coding dir": rel(root)})
    for p in (DATA_PROCESSED / "claim_alignments_v2.parquet", DATA_INTERIM / "actions_v2.parquet"):
        if not p.exists():
            run.fail(f"{rel(p)} not found", "run data_processing/01 to 03 first")
    if not ex.exists() or not list(ex.glob("T*_C*.csv")):
        run.fail(f"no exports in {rel(ex)}", "Copy the coders' Export CSV files there, then run again.")

    with run.step("loading", total=3) as st:
        df = load_exports(ex)
        claims = pd.read_parquet(DATA_PROCESSED / "claim_alignments_v2.parquet")
        actions = pd.read_parquet(DATA_INTERIM / "actions_v2.parquet")
        coverage = pd.read_parquet(DATA_PROCESSED / "coverage_v2.parquet")
        samples = {t: pd.read_csv(sm / f"{t}_sample.csv") for t in ("T1", "T2", "T3", "T4")}
        st.detail(f"{len(df):,} coded fields")

    with run.step("scoring") as st:
        res = {"T1": t1_scores(df, samples["T1"], claims), "T2": t2_scores(df, samples["T2"], claims, actions),
               "T3": t3_scores(df, samples["T3"], coverage), "T4": t4_scores(df, samples["T4"], actions),
               "intercoder": intercoder(df)}
        st.detail(f"{len(res['intercoder'])} overlap statistics")

    with run.step("writing outputs") as st:
        save_csv(pd.DataFrame(res["intercoder"]), OUT.csv("intercoder_agreement.csv"), run)
        if "coverage" in res["T2"]:
            save_csv(pd.DataFrame(res["T2"]["coverage"]), OUT.csv("t2_matcher_coverage.csv"), run)
        save_json(res, OUT.json("human_coding_scores.json"), run, manifest=run_manifest(run, cfg))
        save_txt(json.dumps(res, indent=2, default=str), OUT.txt("human_coding_scores.txt"), run)
        st.detail("csv + json + txt")

    run.summary({"coded fields": len(df), "overlap statistics": len(res["intercoder"])})
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
