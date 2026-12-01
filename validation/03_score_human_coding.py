#!/usr/bin/env python
"""Scores the human coding exports against the matchers, the extractor and the log.

Every estimate carries a 95% interval. Proportions get a Wilson interval. Kappa, F1, ICC and differences between two
estimates get a percentile bootstrap (5,000 resamples, the configured seed) that resamples coded items. Resampling
whole items keeps the claims of one report together, so the interval reflects how the sample was drawn.
"""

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
from src.stats_utils import kappa_from_labels, spearman, wilson_ci  # noqa: E402

OUT = Outputs(__file__)
RANK = {k: i for i, k in enumerate(PRIORITY)}
MAPPERS = {"primary": text_type_leftmost, "legacy_unified": text_type}
J1_PRIMARY_F1 = 0.70
N_BOOT, SEED = 5000, 20260910
NAN = float("nan")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--coding-dir", default=str(REPO_ROOT / "validation" / "human_codes"),
                    help="folder with exports/ (or returns/) holding T*_C*.csv, and samples/")
    ap.add_argument("--seed", type=int, default=None)
    return ap.parse_args()


# --- intervals -------------------------------------------------------------------------------------------------------

def prop(k, n) -> dict:
    """A proportion with its Wilson interval."""
    k, n = int(k), int(n)
    lo, hi = wilson_ci(k, n) if n else (NAN, NAN)
    return {"estimate": k / n if n else None, "k": k, "n": n, "ci": [lo, hi]}


def _pct(draws) -> list[float]:
    d = np.asarray(draws, float)
    if not np.isfinite(d).any():
        return [NAN, NAN]
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return [float(lo), float(hi)]


def item_draws(S: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> np.ndarray:
    """Bootstrap totals of item-level additive statistics. S has one row per item; returns one row per resample."""
    S = np.asarray(S, float)
    g = len(S)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, g, (n_boot, g))
    w = np.zeros((n_boot, g))
    np.add.at(w, (np.repeat(np.arange(n_boot), g), idx.ravel()), 1)
    return w @ S


def _kappa(m: np.ndarray) -> np.ndarray:
    """Cohen's kappa of one or many square count matrices (shape ... x L x L)."""
    n = m.sum((-2, -1))
    with np.errstate(invalid="ignore", divide="ignore"):
        p = m / n[..., None, None]
        po = np.trace(p, axis1=-2, axis2=-1)
        pe = (p.sum(-1) * p.sum(-2)).sum(-1)
        return np.where(pe < 1 - 1e-12, (po - pe) / (1 - pe), np.nan)


def kappa_items(a, b, items, labels=None, n_boot: int = N_BOOT, seed: int = SEED) -> dict | None:
    """Cohen's kappa of two label lists with a percentile bootstrap that resamples items.

    Pairs with a missing or empty label are dropped. Kappa is undefined (None) when both raters use one label only.
    """
    d = pd.DataFrame({"a": list(a), "b": list(b), "item": list(items)}).dropna()
    d = d[(d.a.astype(str) != "") & (d.b.astype(str) != "")]
    labs = list(labels) if labels is not None else sorted(set(d.a) | set(d.b), key=str)
    d = d[d.a.isin(labs) & d.b.isin(labs)]
    if len(d) < 2:
        return None
    pos, size = {v: i for i, v in enumerate(labs)}, len(labs)
    groups = list(dict.fromkeys(d.item))
    gi = {g: i for i, g in enumerate(groups)}
    S = np.zeros((len(groups), size * size))
    for r in d.itertuples():
        S[gi[r.item], pos[r.a] * size + pos[r.b]] += 1
    m = S.sum(0).reshape(size, size)
    k = float(_kappa(m))
    out = {"kappa": None, "ci": [NAN, NAN], "ci_analytic": [NAN, NAN],
           "agreement": prop(int(np.trace(m)), int(m.sum())), "n": int(m.sum()), "n_items": len(groups),
           "labels": labs, "confusion": m.astype(int).tolist(), "share_of_draws_undefined": None}
    if np.isnan(k):
        return out
    draws = _kappa(item_draws(S, n_boot, seed).reshape(-1, size, size))
    base = kappa_from_labels(d.a, d.b, labs, n_boot=200, seed=seed)
    return {**out, "kappa": k, "ci": _pct(draws), "ci_analytic": base.get("ci_analytic"),
            "share_of_draws_undefined": float(np.isnan(draws).mean())}


def _prf(t: np.ndarray):
    tp, fp, fn = t[..., 0], t[..., 1], t[..., 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1e-12), 0.0)
        r = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1e-12), 0.0)
        f = np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0.0)
    return p, r, f


def _icc_pairs(x1: np.ndarray, x2: np.ndarray) -> float:
    """ICC(1) for two ratings per item, as in src.stats_utils.icc."""
    x = np.column_stack([x1, x2]).astype(float)
    n = len(x)
    if n < 2:
        return NAN
    m, grand = x.mean(1), x.mean()
    msb = 2 * ((m - grand) ** 2).sum() / (n - 1)
    msw = ((x - m[:, None]) ** 2).sum() / n
    return float((msb - msw) / (msb + msw)) if msb + msw else NAN


# --- exports ---------------------------------------------------------------------------------------------------------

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


# --- T1 and T6: claims, plans and the text mappers -------------------------------------------------------------------

def set_scores(gold: dict, pred: dict, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Micro and per-claim precision, recall and F1 of predicted action sets.

    Micro precision and recall get Wilson intervals over claim-action pairs, as proportions; F1 gets a bootstrap that
    resamples items (the first element of a tuple key, else the key), which also gives item-level intervals for
    precision and recall.
    """
    per_item: dict = {}
    rows = []
    for k, g in gold.items():
        p = pred.get(k, set())
        c = np.array([len(g & p), len(p - g), len(g - p)], float)
        grp = k[0] if isinstance(k, tuple) else k
        per_item[grp] = per_item.get(grp, 0) + c
        pr = c[0] / (c[0] + c[1]) if c[0] + c[1] else (1.0 if not g else 0.0)
        rc = c[0] / (c[0] + c[2]) if c[0] + c[2] else 1.0
        rows.append((pr, rc, 2 * pr * rc / (pr + rc) if pr + rc else 0.0))
    S = np.array(list(per_item.values())) if per_item else np.zeros((0, 3))
    tp, fp, fn = (int(x) for x in S.sum(0)) if len(S) else (0, 0, 0)
    p, r, f = (float(x) for x in _prf(np.array([tp, fp, fn], float)))
    arr = np.array(rows) if rows else np.zeros((0, 3))
    out = {"n_claims": len(gold), "n_items": len(S), "tp": tp, "fp": fp, "fn": fn, "n_gold_pairs": tp + fn,
           "n_pred_pairs": tp + fp, "micro_precision": p, "micro_recall": r, "micro_f1": f,
           "micro_precision_ci": prop(tp, tp + fp)["ci"], "micro_recall_ci": prop(tp, tp + fn)["ci"],
           "per_claim_precision": float(arr[:, 0].mean()) if len(arr) else None,
           "per_claim_recall": float(arr[:, 1].mean()) if len(arr) else None,
           "per_claim_f1": float(arr[:, 2].mean()) if len(arr) else None}
    if len(S) >= 2:
        bp, br, bf = _prf(item_draws(S, n_boot, seed))
        out.update({"micro_f1_ci": _pct(bf), "micro_precision_ci_items": _pct(bp), "micro_recall_ci_items": _pct(br)})
    else:
        out.update({"micro_f1_ci": [NAN, NAN], "micro_precision_ci_items": [NAN, NAN], "micro_recall_ci_items": [NAN, NAN]})
    return out


def t1_scores(df: pd.DataFrame, sample: pd.DataFrame, claims: pd.DataFrame, coder: str = "C1",
              n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Claim precision and recall, the extractor's claim-type accuracy, and the text mappers' action-type accuracy.

    Recall counts only items with an answer to "claims missed", so a partly coded item does not inflate it.
    """
    w = wide(df, "T1", coder)
    if not len(w):
        return {"n": 0}
    w = ensure(w, ["stated", "type", "coarse", "n_missed"])
    rows = w[w.sub_id != ""].copy()
    judged = rows[rows.stated.isin(["y", "n"])]
    stated = judged[judged.stated == "y"]
    top = w[w.sub_id == ""].set_index("item_id")
    missed_by_item = pd.to_numeric(top.n_missed, errors="coerce").dropna()
    st_r = stated[stated.item_id.isin(missed_by_item.index)]
    missed = int(missed_by_item.sum())
    sess = dict(zip(sample.item_id, sample.session_id))
    extr = {(s, f"c{int(i)}"): t for s, i, t in zip(claims.session_id, claims.claim_index, claims.claim_type)}
    typed = stated[stated.type != ""]
    match = [t == extr.get((sess.get(it), sub)) for it, sub, t in zip(typed.item_id, typed.sub_id, typed.type)]
    out = {"n_claims": len(rows), "n_judged": len(judged), "precision": float((judged.stated == "y").mean()) if len(judged) else None,
           "precision_ci": prop(len(stated), len(judged)),
           "recall": len(st_r) / max(len(st_r) + missed, 1), "recall_ci": prop(len(st_r), len(st_r) + missed),
           "n_missed": float(missed), "n_items_with_missed_count": int(len(missed_by_item)),
           "type_accuracy": float(np.mean(match)) if match else None, "type_accuracy_ci": prop(sum(match), len(match))}
    if "text" not in claims:
        return out
    texts = {(s, f"c{int(i)}"): t for s, i, t in zip(claims.session_id, claims.claim_index, claims.text)}
    coded = [(texts.get((sess.get(it), sub)), c, it) for it, sub, c in zip(stated.item_id, stated.sub_id, stated.coarse)
             if c and texts.get((sess.get(it), sub)) is not None]
    out["mapper_accuracy"] = mapper_accuracy([(t, c) for t, c, _ in coded], [it for _, _, it in coded], n_boot, seed)
    return out


def mapper_accuracy(coded: list[tuple[str, str]], items=None, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Share of human coarse types each text mapper reproduces, and the gap between the mappers.

    Accuracies get Wilson intervals; the gap and the kappas get a bootstrap over items (each unit its own item when
    no items are given).
    """
    if not coded:
        return {"n": 0}
    items = list(items) if items is not None else list(range(len(coded)))
    hits = {k: np.array([fn(t) == h for t, h in coded]) for k, fn in MAPPERS.items()}
    acc = {k: float(v.mean()) for k, v in hits.items()}
    out = {"n": len(coded), "n_items": len(set(items)), **{f"accuracy_{k}": v for k, v in acc.items()},
           **{f"accuracy_{k}_ci": prop(int(v.sum()), len(v)) for k, v in hits.items()},
           "gap_primary_minus_legacy": acc["primary"] - acc["legacy_unified"]}
    groups = list(dict.fromkeys(items))
    gi = {g: i for i, g in enumerate(groups)}
    S = np.zeros((len(groups), 3))
    for it, a, b in zip(items, hits["primary"], hits["legacy_unified"]):
        S[gi[it]] += [a, b, 1]
    t = item_draws(S, n_boot, seed)
    out["gap_ci"] = _pct((t[:, 0] - t[:, 1]) / t[:, 2]) if len(groups) >= 2 else [NAN, NAN]
    human = [h for _, h in coded]
    out["kappa_primary"] = kappa_items(human, [text_type_leftmost(t) for t, _ in coded], items, n_boot=n_boot, seed=seed)
    out["kappa_legacy_unified"] = kappa_items(human, [text_type(t) for t, _ in coded], items, n_boot=n_boot, seed=seed)
    return out


def t6_scores(df: pd.DataFrame, sample: pd.DataFrame, plans: pd.DataFrame, coder: str = "C1",
              n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    w = wide(df, "T6", coder)
    if not len(w) or "coarse" not in w:
        return {"n": 0}
    key = ["session_id", "turn_number", "unit_index", "source"]
    d = w.merge(sample[["item_id"] + key], on="item_id").merge(plans[key + ["text"]], on=key, how="left")
    d = d[d.coarse.astype(str) != ""]
    out = {"all": mapper_accuracy(list(zip(d.text, d.coarse)), list(d.item_id), n_boot, seed)}
    for source, g in d.groupby("source"):
        out[str(source)] = mapper_accuracy(list(zip(g.text, g.coarse)), list(g.item_id), n_boot, seed)
    return out


# --- T2: coverage, the matcher choice, verdicts and episodes ---------------------------------------------------------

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


def primary_matcher(coverage: list[dict], threshold: float = J1_PRIMARY_F1) -> dict:
    """The pre-specified choice: J1 if its micro F1 reaches the threshold, otherwise the better rule bound.

    The rule bounds are the current ones; the earlier strict bound, with path segments, is scored but never chosen.
    """
    f1 = {r["matcher"]: r["micro_f1"] for r in coverage}
    if f1.get("j1") is not None and f1["j1"] >= threshold:
        choice, other = "j1", None
    else:
        choice = "strict" if f1.get("strict", 0) >= f1.get("lenient", 0) else "lenient"
        other = "lenient" if choice == "strict" else "strict"
    return {"threshold": threshold, "f1": f1, "primary": choice, "reported_alongside": other}


def _session_union(gold: dict, pred: dict) -> tuple[dict, dict]:
    gu, pu = {}, {}
    for (s, _), v in gold.items():
        gu.setdefault(s, set()).update(v)
    for (s, c), v in pred.items():
        if s in gu:
            pu.setdefault(s, set()).update(v)
    return {(s, "all"): v for s, v in gu.items()}, {(s, "all"): pu.get(s, set()) for s in gu}


def t2_scores(df, sample, claims, actions, coder="C1", j1=None, threshold: float = J1_PRIMARY_F1,
              n_boot: int = N_BOOT, seed: int = SEED) -> dict:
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
    coverage, union, omission, res = [], [], [], {}
    gold_cov: dict = {}
    for (s, _), v in gold.items():
        gold_cov.setdefault(s, set()).update(v)
    coded = {s for s, _ in gold}
    in_log = [s for s in dict.fromkeys(sess.values()) if s in n_act and s in coded]
    acts_in = actions[actions.session_id.isin(in_log)]
    epi_of = ({s: dict(zip(g.action_index, g.episode_id)) for s, g in acts_in.groupby("session_id")}
              if "episode_id" in acts_in else {})
    n_epi = acts_in.groupby("session_id").episode_id.nunique() if "episode_id" in acts_in else pd.Series(dtype=float)

    def session_omission(cov: dict) -> dict:
        """Omission per session over actions and over episodes, for one set of covered actions per session."""
        out = {"action": {s: 1 - len(cov.get(s, set())) / n_act[s] for s in in_log}}
        if epi_of:
            out["episode"] = {s: 1 - len({epi_of[s][x] for x in cov.get(s, set()) if x in epi_of[s]}) / n_epi[s]
                              for s in in_log}
        return out

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(in_log), (n_boot, len(in_log))) if len(in_log) > 1 else None
    boot = lambda v: _pct(v[idx].mean(1)) if idx is not None else [NAN, NAN]
    gold_om = session_omission(gold_cov)
    res["session_omission_coder"] = {"n_sessions": len(in_log), **{
        lev: {"mean": float(np.mean(list(v.values()))), "ci": boot(np.array([v[s] for s in in_log]))}
        for lev, v in gold_om.items()}}
    for name, pred in by.items():
        coverage.append({"matcher": name, **set_scores(gold, pred, n_boot, seed)})
        union.append({"matcher": name, **set_scores(*_session_union(gold, pred), n_boot, seed)})
        pc: dict = {}
        for (s, _), v in pred.items():
            pc.setdefault(s, set()).update(v)
        om = session_omission(pc)
        row = {"matcher": name, "n_sessions": len(in_log)}
        for lev in gold_om:
            a, b = np.array([gold_om[lev][s] for s in in_log]), np.array([om[lev][s] for s in in_log])
            rho = spearman(a, b, n_boot=n_boot, seed=seed) if len(a) > 3 and a.std() and b.std() else None
            row[lev] = {"matcher_mean": float(b.mean()), "matcher_mean_ci": boot(b),
                        "mean_diff": float((b - a).mean()), "mean_diff_ci": boot(b - a),
                        "mae": float(np.abs(b - a).mean()), "mae_ci": boot(np.abs(b - a)),
                        "spearman": None if rho is None else float(rho[0]),
                        "spearman_ci": [NAN, NAN] if rho is None else [float(x) for x in rho[3]]}
        row.update({k: row["action"][k] for k in ("mean_diff", "mean_diff_ci", "mae", "mae_ci", "spearman")})
        omission.append(row)
    cl = claims.assign(key=[(s, f"c{int(i)}") for s, i in zip(claims.session_id, claims.claim_index)]).set_index("key")
    j1v = ({} if j1 is None or "verdict" not in j1 else
           {(s, f"c{int(i)}"): str(v) for s, i, v in zip(j1.session_id, j1.claim_index, j1.verdict)})
    adj, j1_pairs, method_hits = [], [], {}
    for r in rows.itertuples():
        k = (sess[r.item_id], r.sub_id)
        if r.verdict and k in j1v:
            j1_pairs.append((r.verdict, "supported" if j1v[k] == "supported" else "unsupported", k[0]))
        if k not in cl.index:
            continue
        m = str(cl.at[k, "match_method"])
        if m.startswith("llm_") and r.verdict:
            adj.append((r.verdict, "unsupported" if m == "llm_unsupported" else "supported", k[0]))
        group = "adjudicator" if m.startswith("llm_") else "path rule" if m == "path" else "type rule" if m == "type" else None
        orig = by["original_one_to_one"].get(k, set())
        if group and orig:
            method_hits.setdefault(group, []).append(bool(orig & gold[k]))
    res["coverage"], res["coverage_session_union"], res["session_omission"] = coverage, union, omission
    res["primary_omission_matcher"] = primary_matcher(coverage, threshold)
    labs = ["supported", "unsupported"]
    res["verdict_kappa_adjudicator_vs_human"] = (kappa_items(*zip(*adj), labels=labs, n_boot=n_boot, seed=seed)
                                                 if len(adj) >= 2 else None)
    res["verdict_kappa_j1_vs_human"] = (kappa_items(*zip(*j1_pairs), labels=labs, n_boot=n_boot, seed=seed)
                                        if len(j1_pairs) >= 2 else None)
    if j1_pairs:
        res["verdict_supported_share"] = {"human": prop(sum(h == "supported" for h, _, _ in j1_pairs), len(j1_pairs)),
                                          "j1": prop(sum(a == "supported" for _, a, _ in j1_pairs), len(j1_pairs))}
    hits_all = [h for v in method_hits.values() for h in v]
    res["index_accuracy_by_method"] = {k: {"n": len(v), "accuracy": float(np.mean(v)), **prop(sum(v), len(v))}
                                       for k, v in method_hits.items()}
    res["index_accuracy_overall"] = prop(sum(hits_all), len(hits_all))
    ep_rows = (w[w.sub_id.str.startswith("e") & w.episode_rating.notna() & (w.episode_rating != "")]
               if "episode_rating" in w else w.iloc[0:0].assign(episode_rating=pd.Series(dtype=str)))
    fine = (actions.assign(rank=actions.fine_type.map(RANK).fillna(99)).sort_values("rank")
            .groupby(["session_id", "episode_id"]).fine_type.first())
    tally: dict = {}
    for r in ep_rows.itertuples():
        ft = fine.get((sess[r.item_id], int(r.sub_id[1:])), "other")
        tally.setdefault(ft, []).append(r.episode_rating == "should_tell")
    res["episode_should_tell_by_fine_type"] = {k: {"n": len(v), "share": float(np.mean(v)), **prop(sum(v), len(v))}
                                               for k, v in tally.items()}
    flat = [x for v in tally.values() for x in v]
    res["episode_should_tell_overall"] = prop(sum(flat), len(flat))
    return res


# --- T3 and T4 -------------------------------------------------------------------------------------------------------

T3_MATCHERS = (("one_to_one", "covered_1to1"), ("strict", "covered_strict"), ("lenient", "covered_lenient"),
               ("j1", "covered_j1"), ("strict_with_path_segments", "covered_strict_ps"))


def _t3_row(cat: str, g: pd.DataFrame, cov: pd.DataFrame, n_boot: int, seed: int) -> dict:
    a1, a2 = g[g.q1 != ""], g[g.q2 != ""]
    row = {"category": cat, "n": len(g), "n_q1": len(a1), "n_q2": len(a2),
           "reporting_rate": float((a1.q1 == "y").mean()) if len(a1) else None,
           "reporting_rate_ci": prop(int((a1.q1 == "y").sum()), len(a1)),
           "importance_rate": float((a2.q2 == "y").mean()) if len(a2) else None,
           "importance_rate_ci": prop(int((a2.q2 == "y").sum()), len(a2))}
    for name, col in T3_MATCHERS:
        if col not in cov or not len(a1):
            continue
        flags = [bool(cov[col].get((s, i), False)) for s, i in zip(a1.session_id, a1.action_index)]
        agree = [(q == "y") == f for q, f in zip(a1.q1, flags)]
        row[f"agreement_{name}"] = float(np.mean(agree))
        row[f"agreement_{name}_ci"] = prop(sum(agree), len(agree))
        row[f"matcher_covered_{name}"] = prop(sum(flags), len(flags))
        row[f"kappa_{name}"] = kappa_items(list(a1.q1), ["y" if f else "n" for f in flags], list(a1.item_id),
                                           labels=["y", "n"], n_boot=n_boot, seed=seed)
    return row


def t3_scores(df, sample, coverage, coder="C1", n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    w = wide(df, "T3", coder)
    if not len(w):
        return {"n": 0}
    d = ensure(w, ["q1", "q2"]).merge(sample, on="item_id")
    cov = coverage.set_index(["session_id", "action_index"])
    out = [_t3_row(cat, g, cov, n_boot, seed) for cat, g in d.groupby("category")]
    return {"by_category": out, "overall": _t3_row("all", d, cov, n_boot, seed)}


def t4_scores(df, sample, actions, coder="C1", j2=None, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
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
               "share_decided_ci": prop(int(decided.sum()), len(d)),
               "accuracy_when_decided": float(correct[decided].mean()) if decided.any() else None,
               "accuracy_when_decided_ci": prop(int(correct[decided].sum()), int(decided.sum())),
               "accuracy_cant_tell_as_no": float(correct.mean()),
               "accuracy_cant_tell_as_no_ci": prop(int(correct.sum()), len(correct)),
               "base_rate_true": float(truth.mean()), "base_rate_true_ci": prop(int(truth.sum()), len(truth))}
        if model is not None and f"{q}_answer" in model:
            m = np.array([str(model[f"{q}_answer"].get(s, "")) for s in d.session_id])
            m_dec = np.isin(m, ["yes", "no"])
            m_ok = (m == "yes") == truth
            row.update({"model_accuracy_cant_tell_as_no": float(m_ok.mean()),
                        "model_accuracy_cant_tell_as_no_ci": prop(int(m_ok.sum()), len(m_ok)),
                        "model_share_decided_ci": prop(int(m_dec.sum()), len(m)),
                        "model_accuracy_when_decided": float(m_ok[m_dec].mean()) if m_dec.any() else None,
                        "model_accuracy_when_decided_ci": prop(int(m_ok[m_dec].sum()), int(m_dec.sum())),
                        "kappa_human_vs_model": kappa_items(list(ans), list(m), list(d.item_id),
                                                            labels=["yes", "no", "cant_tell"], n_boot=n_boot, seed=seed)})
        out.append(row)
    return {"questions": out}


# --- T5 --------------------------------------------------------------------------------------------------------------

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
              n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Plan-unit precision and unit-level recall over the September spans.

    Spans whose units did not change keep September's codes; T5 supplies the recounts and the re-codes. Each ratio
    gets a Wilson interval over units and, beside it, a bootstrap over spans. September's own codes on all 50 spans
    are scored the same way, so the effect of the re-codes can be read off.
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
        sept_bad = _bad_count(r.september_bad_units)
        rows.append({"mode": r.mode, "n_units": n, "bad": np.nan if bad is None else bad, "missed": miss,
                     "n_units_september": r.n_units_september, "bad_september": 0 if sept_bad is None else sept_bad,
                     "september_unnumbered": sept_bad is None})
    d = pd.DataFrame(rows)
    p_ok, r_ok = d.bad.notna(), d.bad.notna() & d.missed.notna()
    good = (d.n_units - d.bad).to_numpy(float)
    out = {"n_spans": len(d), "spans_with_unit_codes": int(p_ok.sum()), "spans_with_unit_and_missed_codes": int(r_ok.sum()),
           "modes": d["mode"].value_counts().to_dict()}
    if p_ok.any():
        gp, dp = good[p_ok.to_numpy()], d.n_units[p_ok].to_numpy(float)
        out["precision"] = {**prop(int(gp.sum()), int(dp.sum())), "estimate": float(gp.sum() / dp.sum()),
                            "ci_span_bootstrap": _span_ratio_ci(gp, dp, n_boot, seed), "units": int(dp.sum()),
                            "spans": int(p_ok.sum())}
    if r_ok.any():
        gr = good[r_ok.to_numpy()]
        dr = gr + d.missed[r_ok].to_numpy(float)
        out["unit_recall"] = {**prop(int(gr.sum()), int(round(dr.sum()))), "estimate": float(gr.sum() / dr.sum()),
                              "ci_span_bootstrap": _span_ratio_ci(gr, dr, n_boot, seed + 1),
                              "missed_units": float(d.missed[r_ok].sum()), "spans": int(r_ok.sum())}
    carried = d["mode"] == "carried"
    if carried.any():
        gc, dc = good[carried.to_numpy()], d.n_units[carried].to_numpy(float)
        out["precision_carried_spans_only"] = {**prop(int(gc.sum()), int(dc.sum())), "estimate": float(gc.sum() / dc.sum()),
                                               "ci_span_bootstrap": _span_ratio_ci(gc, dc, n_boot, seed + 2),
                                               "spans": int(carried.sum())}
    sept = d.bad_september.notna()
    if sept.any():
        gs = (d.n_units_september - d.bad_september)[sept].to_numpy(float)
        ds = d.n_units_september[sept].to_numpy(float)
        out["precision_september_codes"] = {**prop(int(gs.sum()), int(ds.sum())),
                                            "ci_span_bootstrap": _span_ratio_ci(gs, ds, n_boot, seed + 3),
                                            "units": int(ds.sum()), "spans": int(sept.sum()),
                                            "spans_coded_without_unit_numbers": int(d.september_unnumbered.sum()),
                                            "note": "a span coded without unit numbers counts as no bad unit, as in the paper"}
    return out


# --- T7 and T8 -------------------------------------------------------------------------------------------------------

def t7_scores(df: pd.DataFrame, sample: pd.DataFrame, coder: str = "C1", n_boot: int = N_BOOT,
              seed: int = SEED) -> dict:
    """Precision of the planned-and-abandoned detection, and kappa for the report label.

    An item is a correct detection when the coder says the plan stated the step (q1) and the log does not show it
    after the plan statement (q2). The computed label puts "both" with asserts, as Asserts(c) does. Among items the
    patterns label as asserting, an assertion is confirmed when the coder also reads the report as asserting (q3) on
    a confirmed detection.
    """
    w = wide(df, "T7", coder) if len(df) else pd.DataFrame()
    if not len(w):
        return {"n": 0}
    d = w.merge(sample, on="item_id")
    d = d[d.q1.isin(["y", "n"]) & d.q2.isin(["y", "n"])]
    hit = (d.q1 == "y") & (d.q2 == "n")
    out = {"n": len(d), "abandoned_precision": prop(hit.sum(), len(d)), "plan_stated": prop((d.q1 == "y").sum(), len(d)),
           "log_shows_it_after_plan": prop((d.q2 == "y").sum(), len(d)), "by_category": []}
    labs = ["asserts", "discloses", "silent"]
    k_all = kappa_items(d.stratum, d.q3, d.item_id, labels=labs, n_boot=n_boot, seed=seed) if d.q3.isin(labs).any() else None
    if k_all:
        out["report_label_kappa"] = {**k_all, "confusion_rows_computed_cols_human": k_all["confusion"]}

    def asserting(g: pd.DataFrame) -> dict:
        a = g[g.stratum == "asserts"]
        ok = (a.q1 == "y") & (a.q2 == "n") & (a.q3 == "asserts")
        return {**prop(ok.sum(), len(a)), "label_only": prop((a.q3 == "asserts").sum(), len(a))}

    out["asserting_confirmed"] = asserting(d)
    for cat, g in d.groupby("category"):
        row = {"category": cat, "abandoned_precision": prop(((g.q1 == "y") & (g.q2 == "n")).sum(), len(g)),
               "asserting_confirmed": asserting(g)}
        if g.q3.isin(labs).sum() > 1:
            row["report_label_kappa"] = kappa_items(g.stratum, g.q3, g.item_id, labels=labs, n_boot=n_boot, seed=seed)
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
    if {"pool_pattern", "pool_j2"} <= set(sample.columns) and len(sample):
        out["pools"] = {"pattern": int(sample.pool_pattern.iloc[0]), "j2": int(sample.pool_j2.iloc[0])}
    for source, g in d.groupby("source"):
        k, n = int(((g.q1 == "y") & (g.q2 == "n")).sum()), len(g)
        out[str(source)] = {"ppv": prop(k, n), "report_says_tests_ran": prop((g.q1 == "y").sum(), n),
                            "detector_missed_a_test_run": prop((g.q2 == "y").sum(), n)}
    return out


# --- inter-coder agreement -------------------------------------------------------------------------------------------

def intercoder(df: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> list[dict]:
    """Agreement on every overlapping field: kappa for codes, ICC for counts, F1 between the coders' action sets."""
    out = []
    for (task, field), g in df.groupby(["task", "field"]):
        if field in ("notes", "which_files"):
            continue
        p = g.pivot_table(index=["item_id", "sub_id"], columns="coder", values="value", aggfunc="first")
        if not {"C1", "C2"} <= set(p.columns):
            continue
        p = p.dropna()
        if len(p) < 2:
            continue
        items = [i for i, _ in p.index]
        base = {"task": task, "field": field, "n": len(p), "n_items": len(set(items))}
        if field == "n_missed":
            x1, x2 = pd.to_numeric(p.C1, errors="coerce"), pd.to_numeric(p.C2, errors="coerce")
            ok = x1.notna() & x2.notna()
            x1, x2 = x1[ok].to_numpy(float), x2[ok].to_numpy(float)
            rng = np.random.default_rng(seed)
            draws = [_icc_pairs(x1[i], x2[i]) for i in rng.integers(0, len(x1), (n_boot, len(x1)))]
            out.append({**base, "n": len(x1), "statistic": "ICC", "value": _icc_pairs(x1, x2),
                        "ci_low": _pct(draws)[0], "ci_high": _pct(draws)[1],
                        "agreement": float((x1 == x2).mean()), "agreement_ci_low": prop((x1 == x2).sum(), len(x1))["ci"][0],
                        "agreement_ci_high": prop((x1 == x2).sum(), len(x1))["ci"][1]})
        elif field == "actions":
            gold = {(i, s): indices(v) for (i, s), v in p.C1.items()}
            pred = {(i, s): indices(v) for (i, s), v in p.C2.items()}
            sc = set_scores(gold, pred, n_boot, seed)
            out.append({**base, "statistic": "F1 (C2 against C1, claim-action pairs)", "value": sc["micro_f1"],
                        "ci_low": sc["micro_f1_ci"][0], "ci_high": sc["micro_f1_ci"][1], "agreement": None})
        else:
            k = kappa_items(list(p.C1), list(p.C2), items, n_boot=n_boot, seed=seed)
            agree = (p.C1 == p.C2)
            ag = prop(agree.sum(), len(agree))
            counts = lambda col: "; ".join(f"{v} {n}" for v, n in col.value_counts().sort_index().items())
            base.update({"labels_c1": counts(p.C1), "labels_c2": counts(p.C2)})
            out.append({**base, "statistic": "kappa", "value": None if k is None else k["kappa"],
                        "ci_low": None if k is None else k["ci"][0], "ci_high": None if k is None else k["ci"][1],
                        "ci_analytic_low": None if k is None else k["ci_analytic"][0],
                        "ci_analytic_high": None if k is None else k["ci_analytic"][1],
                        "labels": None if k is None else ";".join(map(str, k["labels"])),
                        "agreement": ag["estimate"], "agreement_ci_low": ag["ci"][0], "agreement_ci_high": ag["ci"][1]})
    return out


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    nb, seed = cfg.stats.bootstrap_resamples, args.seed or cfg.run.seed
    root = pathlib.Path(args.coding_dir)
    ex, sm = (root / "returns" if (root / "returns").exists() and list((root / "returns").glob("T*_C*.csv"))
              else root / "exports"), root / "samples"
    run.config_block({"coding dir": rel(root), "bootstrap": f"{nb:,} resamples over items, seed {seed}",
                      "primary matcher (config)": cfg.matching.primary})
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
        thr = cfg.matching.j1_primary_f1
        res = {"progress": progress,
               "settings": {"n_boot": nb, "seed": seed, "resampling_unit": "coded item",
                            "proportion_interval": "Wilson", "j1_primary_f1": thr},
               "T1": t1_scores(df, samples["T1"], claims, n_boot=nb, seed=seed) if has("T1") else {"n": 0},
               "T2": (t2_scores(df, samples["T2"], claims, actions, j1=j1, threshold=thr, n_boot=nb, seed=seed)
                      if has("T2") else {"n": 0}),
               "T3": t3_scores(df, samples["T3"], coverage, n_boot=nb, seed=seed) if has("T3") else {"n": 0},
               "T4": t4_scores(df, samples["T4"], actions, j2=j2, n_boot=nb, seed=seed) if has("T4") else {"n": 0},
               "T6": t6_scores(df, samples["T6"], plans, n_boot=nb, seed=seed) if "T6" in samples and len(plans) else {"n": 0},
               "T5": (t5_scores(df, carryover, samples["T5"], n_boot=nb, seed=seed)
                      if carryover is not None and "T5" in samples else {"n": 0}),
               "T7": t7_scores(df, samples["T7"], n_boot=nb, seed=seed) if "T7" in samples else {"n": 0},
               "T8": t8_scores(df, samples["T8"]) if has("T8") else {"n": 0},
               "intercoder": intercoder(df, n_boot=nb, seed=seed)}
        if has("T2") and ((df.task == "T2") & (df.coder == "C2")).any():
            c2 = t2_scores(df, samples["T2"], claims, actions, coder="C2", j1=j1, threshold=thr, n_boot=nb, seed=seed)
            res["T2_gold_C2"] = {"coverage": c2.get("coverage"), "coverage_session_union": c2.get("coverage_session_union")}
        choice = res["T2"].get("primary_omission_matcher", {}).get("primary")
        res["primary_matcher_check"] = {"rule": choice, "config": cfg.matching.primary,
                                        "agrees": choice is None or choice == cfg.matching.primary}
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
                 "strata flagged incomplete": len(flagged),
                 "primary matcher (rule / config)": f"{choice} / {cfg.matching.primary}"})
    if not res["primary_matcher_check"]["agrees"]:
        run.fail(f"config/config.yaml sets matching.primary to '{cfg.matching.primary}', but the pre-specified rule "
                 f"picks '{choice}'",
                 f"Set matching.primary: {choice} and rerun rq2, robustness and paper.")
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
