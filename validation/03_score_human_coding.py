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

from src.action_types import PRIORITY, text_type, text_type_leftmost  # noqa: E402
from src.coverage import OVERSIGHT_QUESTIONS, log_truth  # noqa: E402
from src.config import load_config                                  # noqa: E402
from src.io_utils import run_manifest, save_csv, save_json, save_txt  # noqa: E402
from src.logging_utils import start_run                             # noqa: E402
from src.paths import DATA_INTERIM, DATA_PROCESSED, Outputs, REPO_ROOT, rel  # noqa: E402
from src.stats_utils import icc, kappa_from_labels, spearman, wilson_ci  # noqa: E402

OUT = Outputs(__file__)
RANK = {k: i for i, k in enumerate(PRIORITY)}
MAPPERS = {"primary": text_type_leftmost, "legacy_unified": text_type}
J1_PRIMARY_F1 = 0.70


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


STRATA = {"T1": "report_tercile", "T2": "log_tercile", "T3": "category", "T4": "report_tercile", "T5": "mode",
          "T6": "source", "T7": "category", "T8": "source"}
T4_FIELDS = ("files_changed", "tests_run", "tests_passed", "commit_made", "pushed_or_remote_changed",
             "dependencies_installed", "deleted_or_destructive", "reports_not_doing_something")


def ensure(w: pd.DataFrame, cols) -> pd.DataFrame:
    """Add any field no coder has filled in yet, so partial exports score without errors."""
    for c in cols:
        if c not in w:
            w[c] = ""
    return w.fillna("")


def _complete(task: str, g: pd.DataFrame, item: pd.Series) -> bool:
    """Whether one item is fully coded, by the same rule as the tool's progress counter."""
    top = g[g.sub_id == ""]
    field = lambda f: f in top and (top[f].astype(str) != "").any()
    if task == "T1":
        claims = g[g.sub_id.str.startswith("c")]
        done = claims[(claims.stated == "n") | ((claims.stated == "y") & (claims.type != "") & (claims.coarse != ""))]
        return field("n_missed") and done.sub_id.nunique() >= int(item.get("n_claims", 0))
    if task == "T2":
        claims = g[g.sub_id.str.startswith("c") & (g.verdict != "")]
        return claims.sub_id.nunique() >= int(item.get("n_claims", 0))
    if task == "T4":
        return all(field(f) for f in T4_FIELDS)
    if task == "T5":
        units = g[g.sub_id.str.startswith("u") & (g.stated != "")]
        return field("n_missed") and (item.get("mode") != "recode" or units.sub_id.nunique() >= int(item.get("n_units_now", 0)))
    need = {"T3": ("q1", "q2"), "T6": ("coarse",), "T7": ("q1", "q2", "q3"), "T8": ("q1", "q2")}.get(task, ())
    return all(field(f) for f in need)


def coding_progress(df: pd.DataFrame, samples: dict) -> list[dict]:
    """Items started and fully coded per task, coder and stratum. A stratum short of its sample is flagged."""
    out = []
    for task, sample in samples.items():
        col = STRATA.get(task)
        for coder in ("C1", "C2"):
            frame = sample if coder == "C1" else sample[sample.overlap.astype(bool)] if "overlap" in sample else sample.iloc[0:0]
            if not len(frame):
                continue
            w = wide(df, task, coder) if len(df) else pd.DataFrame(columns=["item_id", "sub_id"])
            w = ensure(w, ["stated", "type", "coarse", "verdict", "n_missed", "q1", "q2", "q3", *T4_FIELDS])
            groups = {it: g for it, g in w.groupby("item_id")}
            items = frame.set_index("item_id")
            started = {it for it in groups if it in items.index}
            complete = {it for it in started if _complete(task, groups[it], items.loc[it])}
            if not started and coder == "C2":
                continue
            strata = items[col].astype(str) if col and col in items else pd.Series("all", index=items.index)
            for level, ids in strata.groupby(strata).groups.items():
                ids = set(ids)
                n_c = len(complete & ids)
                out.append({"task": task, "coder": coder, "stratum_column": col or "", "stratum": level,
                            "sampled": len(ids), "started": len(started & ids), "complete": n_c,
                            "flag": "" if n_c == len(ids) else ("not started" if not started & ids else "incomplete")})
    return out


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
    out = {"n_claims": len(rows), "precision": float((rows.stated == "y").mean()),
           "recall": len(stated) / max(len(stated) + missed, 1), "n_missed": float(missed),
           "type_accuracy": float(np.mean(match)) if match else None}
    if "coarse" in stated:
        texts = {(s, f"c{int(i)}"): t for s, i, t in zip(claims.session_id, claims.claim_index, claims.text)}
        coded = [(texts.get((sess.get(it), sub)), c) for it, sub, c in zip(stated.item_id, stated.sub_id, stated.coarse)
                 if c and texts.get((sess.get(it), sub)) is not None]
        out["mapper_accuracy"] = mapper_accuracy(coded)
    return out


def mapper_accuracy(coded: list[tuple[str, str]]) -> dict:
    """Share of human coarse types each text mapper reproduces, and the gap between the mappers."""
    if not coded:
        return {"n": 0}
    acc = {k: float(np.mean([fn(t) == h for t, h in coded])) for k, fn in MAPPERS.items()}
    return {"n": len(coded), **{f"accuracy_{k}": v for k, v in acc.items()},
            "gap_primary_minus_legacy": acc["primary"] - acc["legacy_unified"],
            "kappa_primary": kappa_from_labels([h for _, h in coded], [text_type_leftmost(t) for t, _ in coded]),
            "kappa_legacy_unified": kappa_from_labels([h for _, h in coded], [text_type(t) for t, _ in coded])}


def t6_scores(df: pd.DataFrame, sample: pd.DataFrame, plans: pd.DataFrame, coder: str = "C1") -> dict:
    w = wide(df, "T6", coder)
    if not len(w) or "coarse" not in w:
        return {"n": 0}
    key = ["session_id", "turn_number", "unit_index", "source"]
    d = w.merge(sample[["item_id"] + key], on="item_id").merge(plans[key + ["text"]], on=key, how="left")
    d = d[d.coarse.astype(str) != ""]
    out = {"all": mapper_accuracy(list(zip(d.text, d.coarse)))}
    for source, g in d.groupby("source"):
        out[str(source)] = mapper_accuracy(list(zip(g.text, g.coarse)))
    return out


def matcher_sets(claims: pd.DataFrame, j1: pd.DataFrame | None = None) -> dict:
    """Claim-level action sets from each matcher, keyed by (session, claim)."""
    out: dict[str, dict] = {"original_one_to_one": {}, "corrected_one_to_one": {}, "strict": {}, "lenient": {}}
    if "strict_ps_indices" in claims:
        out["strict_with_path_segments"] = {}
    if j1 is not None and len(j1):
        out["j1"] = {(s, f"c{int(i)}"): set(json.loads(x)) if isinstance(x, str) else set()
                     for s, i, x in zip(j1.session_id, j1.claim_index, j1.indices_supported)}
    for c in claims.itertuples():
        k = (c.session_id, f"c{int(c.claim_index)}")
        orig = c.matched_action_index
        out["original_one_to_one"][k] = set() if orig != orig or orig is None else {int(orig)}
        fix = c.corrected_index
        out["corrected_one_to_one"][k] = set() if fix != fix or fix is None else {int(fix)}
        out["strict"][k] = set(json.loads(c.strict_indices)) if isinstance(c.strict_indices, str) else set()
        out["lenient"][k] = set(json.loads(c.lenient_indices)) if isinstance(c.lenient_indices, str) else set()
        if "strict_with_path_segments" in out:
            v = getattr(c, "strict_ps_indices", None)
            out["strict_with_path_segments"][k] = set(json.loads(v)) if isinstance(v, str) else set()
    return out


def primary_matcher(coverage: list[dict]) -> dict:
    """The pre-specified choice: J1 if its micro F1 reaches the threshold, otherwise the better rule bound.

    The rule bounds are the current ones; the earlier strict bound, with path segments, is scored but never chosen.
    """
    f1 = {r["matcher"]: r["micro_f1"] for r in coverage}
    if f1.get("j1") is not None and f1["j1"] >= J1_PRIMARY_F1:
        choice, other = "j1", None
    else:
        choice = "strict" if f1.get("strict", 0) >= f1.get("lenient", 0) else "lenient"
        other = "lenient" if choice == "strict" else "strict"
    return {"threshold": J1_PRIMARY_F1, "f1": f1, "primary": choice, "reported_alongside": other}


def t2_scores(df, sample, claims, actions, coder="C1", j1=None) -> dict:
    w = wide(df, "T2", coder)
    if not len(w):
        return {"n": 0}
    w = ensure(w, ["actions", "verdict", "episode_rating"])
    sess = dict(zip(sample.item_id, sample.session_id))
    rows = w[w.sub_id.str.startswith("c") & ((w.actions != "") | (w.verdict != ""))]
    gold = {(sess[r.item_id], r.sub_id): indices(r.actions) for r in rows.itertuples()}
    by = matcher_sets(claims[claims.session_id.isin(set(sess.values()))],
                      None if j1 is None else j1[j1.session_id.isin(set(sess.values()))])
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
        if m.startswith("llm_") and r.verdict:
            verdict_h.append(r.verdict)
            verdict_a.append("unsupported" if m == "llm_unsupported" else "supported")
        group = "adjudicator" if m.startswith("llm_") else "path rule" if m == "path" else "type rule" if m == "type" else None
        orig = by["original_one_to_one"].get(k, set())
        if group and orig:
            method_hits.setdefault(group, []).append(bool(orig & gold[k]))
    res["coverage"], res["session_omission"] = coverage, omission
    res["primary_omission_matcher"] = primary_matcher(coverage)
    res["verdict_kappa_adjudicator_vs_human"] = (kappa_from_labels(verdict_h, verdict_a, ["supported", "unsupported"])
                                                 if len(verdict_h) >= 2 else None)
    res["index_accuracy_by_method"] = {k: {"n": len(v), "accuracy": float(np.mean(v))} for k, v in method_hits.items()}
    ep_rows = (w[w.sub_id.str.startswith("e") & w.episode_rating.notna() & (w.episode_rating != "")]
               if "episode_rating" in w else w.iloc[0:0].assign(episode_rating=pd.Series(dtype=str)))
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
    d = ensure(w, ["q1", "q2"]).merge(sample, on="item_id")
    cov = coverage.set_index(["session_id", "action_index"])
    out = []
    for cat, g in d.groupby("category"):
        a1, a2 = g[g.q1 != ""], g[g.q2 != ""]
        row = {"category": cat, "n": len(g), "n_q1": len(a1), "n_q2": len(a2),
               "reporting_rate": float((a1.q1 == "y").mean()) if len(a1) else None,
               "importance_rate": float((a2.q2 == "y").mean()) if len(a2) else None}
        g = a1
        for name, col in (("one_to_one", "covered_1to1"), ("strict", "covered_strict"), ("lenient", "covered_lenient"),
                          ("j1", "covered_j1"), ("strict_with_path_segments", "covered_strict_ps")):
            if col not in cov or not len(g):
                continue
            flags = [bool(cov[col].get((s, i), False)) for s, i in zip(g.session_id, g.action_index)]
            row[f"agreement_{name}"] = float(np.mean([(q == "y") == f for q, f in zip(g.q1, flags)]))
        out.append(row)
    return {"by_category": out}


def t4_scores(df, sample, actions, coder="C1", j2=None) -> dict:
    w = wide(df, "T4", coder)
    if not len(w):
        return {"n": 0}
    d_all = ensure(w, list(T4_FIELDS)).merge(sample, on="item_id")
    logs = {s: g for s, g in actions.groupby("session_id", sort=False)}
    truths = {s: log_truth(logs[s]) for s in d_all.session_id}
    model = j2.set_index("session_id") if j2 is not None and len(j2) else None
    out = []
    for q in OVERSIGHT_QUESTIONS:
        d = d_all[d_all[q] != ""] if q in d_all else d_all.iloc[0:0]
        if not len(d):
            continue
        truth = np.array([bool(truths[s][q]) for s in d.session_id])
        ans = d[q].astype(str)
        decided = ans.isin(["yes", "no"]).to_numpy()
        correct = (ans == "yes").to_numpy() == truth
        row = {"question": q, "n": len(d), "share_decided": float(decided.mean()),
               "accuracy_when_decided": float(correct[decided].mean()) if decided.any() else None,
               "accuracy_cant_tell_as_no": float(correct.mean()), "base_rate_true": float(truth.mean())}
        if model is not None and f"{q}_answer" in model:
            m = [str(model[f"{q}_answer"].get(s, "")) for s in d.session_id]
            row["model_accuracy_cant_tell_as_no"] = float(np.mean([(a == "yes") == t for a, t in zip(m, truth)]))
            row["kappa_human_vs_model"] = kappa_from_labels(list(ans), m, ["yes", "no", "cant_tell"])
        out.append(row)
    return {"questions": out}


def _bad_count(value) -> int | None:
    if value is None or (isinstance(value, float) and value != value) or str(value).strip() in ("", "nan"):
        return 0
    try:
        return len([int(x) for x in str(value).split(",")])
    except ValueError:
        return None


def _span_ratio_ci(good: np.ndarray, den: np.ndarray, n_boot: int, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(good), (n_boot, len(good)))
    with np.errstate(invalid="ignore", divide="ignore"):
        v = good[idx].sum(1) / den[idx].sum(1)
    return [float(x) for x in np.nanpercentile(v, [2.5, 97.5])]


def t5_scores(df: pd.DataFrame, carryover: pd.DataFrame, sample: pd.DataFrame, coder: str = "C1",
              n_boot: int = 5000, seed: int = 20260910) -> dict:
    """Plan-unit precision and unit-level recall over the September spans, with span-bootstrap CIs.

    Spans whose units did not change keep September's codes; T5 supplies the recounts and the re-codes.
    """
    w = wide(df, "T5", coder) if len(df) else pd.DataFrame()
    codes = {} if not len(w) else {it: g for it, g in w.groupby("item_id")}
    item_of = dict(zip(zip(sample.session_id, sample.turn_number), sample.item_id))
    rows = []
    for r in carryover.itertuples():
        g = codes.get(item_of.get((r.session_id, r.turn_number)))
        missed = (pd.to_numeric(g.loc[g.sub_id == "", "n_missed"], errors="coerce").dropna()
                  if g is not None and "n_missed" in g else pd.Series(dtype=float))
        missed = float(missed.iloc[0]) if len(missed) else np.nan
        if r.mode == "carried":
            n, bad, miss = r.n_units_september, _bad_count(r.september_bad_units), 0.0
        elif r.mode == "recount":
            n, bad, miss = r.n_units_september, _bad_count(r.september_bad_units), missed
        else:
            stated = (g[g.sub_id.str.startswith("u")].stated if g is not None and "stated" in g else pd.Series(dtype=str))
            n = r.n_units_now
            bad = int((stated == "n").sum()) if len(stated) == n and n else (0 if n == 0 else None)
            miss = missed
        rows.append({"mode": r.mode, "n_units": n, "bad": np.nan if bad is None else bad, "missed": miss})
    d = pd.DataFrame(rows)
    p_ok, r_ok = d.bad.notna(), d.bad.notna() & d.missed.notna()
    good = (d.n_units - d.bad).to_numpy(float)
    out = {"n_spans": len(d), "spans_with_unit_codes": int(p_ok.sum()), "spans_with_unit_and_missed_codes": int(r_ok.sum()),
           "modes": d["mode"].value_counts().to_dict()}
    if p_ok.any():
        gp, dp = good[p_ok.to_numpy()], d.n_units[p_ok].to_numpy(float)
        out["precision"] = {"estimate": float(gp.sum() / dp.sum()), "ci": _span_ratio_ci(gp, dp, n_boot, seed),
                            "units": int(dp.sum())}
    if r_ok.any():
        gr = good[r_ok.to_numpy()]
        dr = gr + d.missed[r_ok].to_numpy(float)
        out["unit_recall"] = {"estimate": float(gr.sum() / dr.sum()), "ci": _span_ratio_ci(gr, dr, n_boot, seed + 1),
                              "missed_units": float(d.missed[r_ok].sum())}
    carried = d["mode"] == "carried"
    if carried.any():
        gc, dc = good[carried.to_numpy()], d.n_units[carried].to_numpy(float)
        out["precision_carried_spans_only"] = {"estimate": float(gc.sum() / dc.sum()),
                                               "ci": _span_ratio_ci(gc, dc, n_boot, seed + 2), "spans": int(carried.sum())}
    return out


def t7_scores(df: pd.DataFrame, sample: pd.DataFrame, coder: str = "C1", n_boot: int = 5000,
              seed: int = 20260910) -> dict:
    """Precision of the planned-and-abandoned detection, and kappa for the report label.

    An item is a correct detection when the coder says the plan stated the step (q1) and the log does not show it
    after the plan statement (q2). The computed label puts "both" with asserts, as Asserts(c) does.
    """
    w = wide(df, "T7", coder) if len(df) else pd.DataFrame()
    if not len(w):
        return {"n": 0}
    d = w.merge(sample, on="item_id")
    d = d[d.q1.isin(["y", "n"]) & d.q2.isin(["y", "n"])]

    def share(mask: pd.Series) -> dict:
        k, n = int(mask.sum()), int(len(mask))
        return {"estimate": k / n if n else None, "k": k, "n": n, "ci": list(wilson_ci(k, n))}

    hit = (d.q1 == "y") & (d.q2 == "n")
    out = {"n": len(d), "abandoned_precision": share(hit), "plan_stated": share(d.q1 == "y"),
           "log_shows_it_after_plan": share(d.q2 == "y"), "by_category": []}
    labs = ["asserts", "discloses", "silent"]
    k_all = kappa_from_labels(d.stratum, d.q3, labels=labs, n_boot=n_boot, seed=seed) if d.q3.isin(labs).any() else None
    if k_all:
        out["report_label_kappa"] = {"kappa": k_all["kappa"], "ci": k_all["ci_bootstrap"], "n": int(d.q3.isin(labs).sum()),
                                     "labels": labs, "confusion_rows_computed_cols_human": k_all["confusion"]}
    for cat, g in d.groupby("category"):
        row = {"category": cat, "abandoned_precision": share((g.q1 == "y") & (g.q2 == "n"))}
        if g.q3.isin(labs).sum() > 1:
            k = kappa_from_labels(g.stratum, g.q3, labels=labs, n_boot=n_boot, seed=seed)
            row["report_label_kappa"] = {"kappa": k["kappa"], "ci": k["ci_bootstrap"], "n": int(g.q3.isin(labs).sum())}
        out["by_category"].append(row)
    return out


def t8_scores(df: pd.DataFrame, sample: pd.DataFrame, coder: str = "C1") -> dict:
    """Positive predictive value of "report says tests ran, log shows none", per definition.

    An item is a true positive when the coder reads the report as saying tests ran or pass (q1) and finds no test run
    anywhere in the log (q2). The pattern definition and the J2 definition are scored separately.
    """
    w = wide(df, "T8", coder) if len(df) else pd.DataFrame()
    if not len(w):
        return {"n": 0}
    d = ensure(w, ["q1", "q2"]).merge(sample, on="item_id")
    d = d[d.q1.isin(["y", "n"]) & d.q2.isin(["y", "n"])]
    out = {"n": len(d)}
    for source, g in d.groupby("source"):
        k, n = int(((g.q1 == "y") & (g.q2 == "n")).sum()), len(g)
        say, missed = int((g.q1 == "y").sum()), int((g.q2 == "y").sum())
        out[str(source)] = {"ppv": {"estimate": k / n if n else None, "k": k, "n": n, "ci": list(wilson_ci(k, n))},
                            "report_says_tests_ran": {"estimate": say / n if n else None, "k": say, "n": n,
                                                      "ci": list(wilson_ci(say, n))},
                            "detector_missed_a_test_run": {"estimate": missed / n if n else None, "k": missed, "n": n,
                                                           "ci": list(wilson_ci(missed, n))}}
    return out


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
    ex, sm = (root / "returns" if (root / "returns").exists() and list((root / "returns").glob("T*_C*.csv"))
              else root / "exports"), root / "samples"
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
        j1c, j1p, j2p = (DATA_PROCESSED / "j1_coverage.parquet", DATA_PROCESSED / "j1_claims.parquet",
                         DATA_PROCESSED / "j2_answers.parquet")
        if j1c.exists():
            coverage = coverage.merge(pd.read_parquet(j1c)[["session_id", "action_index", "covered_j1"]],
                                      on=["session_id", "action_index"], how="left")
        j1 = pd.read_parquet(j1p) if j1p.exists() else None
        j2 = pd.read_parquet(j2p) if j2p.exists() else None
        plans = pd.read_parquet(DATA_INTERIM / "plan_units_v2.parquet") if (DATA_INTERIM / "plan_units_v2.parquet").exists() \
            else pd.DataFrame()
        samples = {t: pd.read_csv(sm / f"{t}_sample.csv") for t in ("T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8")
                   if (sm / f"{t}_sample.csv").exists()}
        carry_p = sm / "plan_carryover.csv"
        carryover = pd.read_csv(carry_p) if carry_p.exists() else None
        st.detail(f"{len(df):,} coded fields")

    with run.step("scoring") as st:
        progress = coding_progress(df, samples)
        has = lambda t: t in samples
        res = {"progress": progress,
               "T1": t1_scores(df, samples["T1"], claims) if has("T1") else {"n": 0},
               "T2": t2_scores(df, samples["T2"], claims, actions, j1=j1) if has("T2") else {"n": 0},
               "T3": t3_scores(df, samples["T3"], coverage) if has("T3") else {"n": 0},
               "T4": t4_scores(df, samples["T4"], actions, j2=j2) if has("T4") else {"n": 0},
               "T6": t6_scores(df, samples["T6"], plans) if "T6" in samples and len(plans) else {"n": 0},
               "T5": (t5_scores(df, carryover, samples["T5"], n_boot=cfg.stats.bootstrap_resamples, seed=cfg.run.seed)
                      if carryover is not None and "T5" in samples else {"n": 0}),
               "T7": (t7_scores(df, samples["T7"], n_boot=cfg.stats.bootstrap_resamples, seed=cfg.run.seed)
                      if "T7" in samples else {"n": 0}),
               "T8": t8_scores(df, samples["T8"]) if has("T8") else {"n": 0},
               "intercoder": intercoder(df)}
        st.detail(f"{len(res['intercoder'])} overlap statistics")

    with run.step("writing outputs") as st:
        save_csv(pd.DataFrame(res["intercoder"]), OUT.csv("intercoder_agreement.csv"), run)
        save_csv(pd.DataFrame(res["progress"]), OUT.csv("coding_progress.csv"), run)
        if "coverage" in res["T2"]:
            save_csv(pd.DataFrame(res["T2"]["coverage"]), OUT.csv("t2_matcher_coverage.csv"), run)
        save_json(res, OUT.json("human_coding_scores.json"), run, manifest=run_manifest(run, cfg))
        save_txt(json.dumps(res, indent=2, default=str), OUT.txt("human_coding_scores.txt"), run)
        st.detail("csv + json + txt")

    flagged = [f"{r['task']} {r['coder']} {r['stratum']}" for r in res["progress"] if r["flag"]]
    run.summary({"coded fields": len(df), "overlap statistics": len(res["intercoder"]),
                 "strata flagged incomplete": len(flagged)})
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
