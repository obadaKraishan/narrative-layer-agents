"""Divergence, repair and one-to-one omission under every specification compared."""

from __future__ import annotations

if __package__ in (None, ""):  # pragma: no cover
    import sys as _sys, pathlib as _pl
    _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from src.action_types import (
    fine_text_type, fine_text_type_leftmost, render_phrase, text_target, text_type, text_type_inflected,
    text_type_leftmost, text_type_rq3,
)
from src.coverage import build_log, corrected_one_to_one
from src.sequences import Encoder, batch_lcs, multiset_overlap, ratcliff_length
from src.stats_utils import ols_clustered, spearman

__all__ = ["Spec", "Tables", "Sequences", "SCHEMES", "EXPLORATORY", "WATERFALL", "build_sequences", "coarse_mapper",
           "compute", "omission_one_to_one", "null_distribution", "null_summary", "waterfall_row",
           "plan_table", "session_repo", "load_tables", "fit_block"]

SCHEMES = ("orig6", "shell6", "fine", "fine_target", "multiset")
EXPLORATORY = ("shell6_inflected", "shell6_no_other")


@dataclass(frozen=True)
class Spec:
    exact_lcs: bool = True
    unified_text: bool = True
    seg_fix: bool = True
    dedup: bool = True
    omission_fix: bool = True
    matcher_fix: bool = True
    shell_aware: bool = True
    time_aligned: bool = True
    scheme: str = "shell6"
    source: str = "all"
    text_log: bool = False
    past_phrases: bool = False
    leftmost_mapper: bool = True


def coarse_mapper(spec: Spec):
    return text_type_leftmost if spec.leftmost_mapper else text_type


_BASE = Spec(False, False, False, False, False, False, False, False, leftmost_mapper=False)
_STEPS = [("1 exact LCS", {"exact_lcs": True}),
          ("2a unified text typing (legacy mapper)", {"unified_text": True}),
          ("2b primary text mapper (inflected, leftmost cue)", {"leftmost_mapper": True}),
          ("3 segmentation fix", {"seg_fix": True}),
          ("4 structured-plan deduplication", {"dedup": True}),
          ("5 omission sample fix", {"omission_fix": True}),
          ("6 one-to-one matcher fixes", {"matcher_fix": True}),
          ("7 shell-aware log types", {"shell_aware": True}),
          ("8 time-aligned divergence", {"time_aligned": True})]


def _cumulative() -> list[tuple[str, Spec]]:
    out, spec = [("0 baseline (paper definitions)", _BASE)], _BASE
    for label, change in _STEPS:
        spec = replace(spec, **change)
        out.append((label, spec))
    return out


WATERFALL: list[tuple[str, Spec]] = _cumulative()


@dataclass
class Tables:
    actions: pd.DataFrame
    plans_v1: pd.DataFrame
    plans_v2: pd.DataFrame
    claims: pd.DataFrame
    dropped_spans: pd.DataFrame
    self_report_sessions: set


@dataclass
class Sequences:
    sessions: np.ndarray
    R: np.ndarray
    R_off: np.ndarray
    R_t: np.ndarray
    P_div: np.ndarray
    P_rep: np.ndarray
    P_off: np.ndarray
    P_t: np.ndarray
    P_turn: np.ndarray
    L: np.ndarray
    L_off: np.ndarray
    L_t: np.ndarray
    L_turn: np.ndarray
    multiset: bool
    n_tokens: int


def load_tables(data_interim, data_processed) -> Tables:
    """Read the tables the specifications need. All inputs stay untouched."""
    actions = pd.read_parquet(data_interim / "actions_v2.parquet")
    v2 = pd.read_parquet(data_interim / "plan_units_v2.parquet")
    v1_path = data_interim / "plan_units.parquet"
    v1 = pd.read_parquet(v1_path) if v1_path.exists() else v2.iloc[0:0]
    claims = pd.read_parquet(data_processed / "claim_alignments_v2.parquet")
    spans = pd.read_parquet(data_interim / "narrative_spans_v2.parquet")
    dropped = spans[(spans.turn_type == "assistant_thinking") & (spans.span_role == "neither")]
    retro = spans[(spans.span_role == "retrospective") & (spans.n_chars >= 20)]
    return Tables(actions, v1, v2, claims, dropped[["session_id", "turn_number"]].reset_index(drop=True),
                  set(retro.session_id))


def plan_table(t: Tables, spec: Spec) -> pd.DataFrame:
    if spec.dedup:
        base = t.plans_v2
        if not spec.seg_fix:
            base = pd.concat([base[base.source == "structured"], t.plans_v1[t.plans_v1.source == "prose"]],
                             ignore_index=True)
    else:
        base = t.plans_v1
        if spec.seg_fix and len(t.dropped_spans):
            gone = pd.MultiIndex.from_frame(t.dropped_spans[["session_id", "turn_number"]])
            keys = pd.MultiIndex.from_frame(base[["session_id", "turn_number"]])
            base = base[~((base.source == "prose") & keys.isin(gone))]
    if spec.source in ("structured", "prose"):
        base = base[base.source == spec.source]
    elif spec.source == "both":
        by = base.groupby("session_id").source.nunique()
        base = base[base.session_id.isin(by[by > 1].index)]
    return base.sort_values(["session_id", "turn_number", "unit_index"], kind="mergesort")


def _text_labels(text: pd.Series, spec: Spec, rq3: bool = False) -> list[str]:
    if spec.scheme in ("fine", "fine_target"):
        fn = fine_text_type_leftmost if spec.leftmost_mapper else fine_text_type
        return [fn(x) for x in text]
    if spec.scheme == "shell6_inflected":
        return [text_type_inflected(x) for x in text]
    if rq3:
        return [text_type_rq3(x) for x in text]
    fn = text_type if spec.scheme == "orig6" else coarse_mapper(spec)
    return [fn(x) for x in text]


def _log_labels(actions: pd.DataFrame, spec: Spec) -> list[str]:
    if spec.text_log:
        fn = coarse_mapper(spec)
        return [fn(render_phrase(f, b if isinstance(b, str) else None, spec.past_phrases))
                for f, b in zip(actions.fine_type, actions.action_basename)]
    if spec.scheme == "orig6" or not spec.shell_aware:
        return list(actions.action_type.astype(str))
    if spec.scheme in ("fine", "fine_target"):
        return list(actions.fine_type.astype(str))
    return list(actions.coarse_shell.astype(str))


def _flat(df: pd.DataFrame, sids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    codes = pd.Categorical(df.session_id, categories=sids).codes
    order = np.argsort(codes, kind="mergesort")
    return order, np.concatenate([[0], np.cumsum(np.bincount(codes[codes >= 0], minlength=len(sids)))])


def build_sequences(t: Tables, spec: Spec) -> Sequences:
    """Encode the three records of every session with both a plan and a log."""
    plans = plan_table(t, spec)
    actions = t.actions.sort_values(["session_id", "action_index"], kind="mergesort")
    claims = t.claims
    if "claim_index" in claims:
        claims = claims.sort_values(["session_id", "claim_index"], kind="mergesort")
    if spec.scheme == "shell6_no_other":
        fn = coarse_mapper(spec)
        plans = plans[[x != "other" for x in map(fn, plans.text)]]
        claims = claims[[x != "other" for x in map(fn, claims.text)]]
    sids = np.array(sorted(set(plans.session_id) & set(actions.session_id)), dtype=object)
    plans = plans[plans.session_id.isin(sids)]
    actions = actions[actions.session_id.isin(sids)]
    claims = claims[claims.session_id.isin(sids)]
    tok, tgt = Encoder(), Encoder()
    use_targets = spec.scheme == "fine_target"

    o_p, p_off = _flat(plans, sids)
    p_div = tok(_text_labels(plans.text, spec))[o_p]
    p_rep = (tok(_text_labels(plans.text, spec, rq3=True))[o_p]
             if not spec.unified_text else p_div)
    p_t = tgt([text_target(x) if use_targets else None for x in plans.text])[o_p]
    p_turn = plans.turn_number.to_numpy(dtype=np.int64)[o_p]

    o_l, l_off = _flat(actions, sids)
    lab = tok(_log_labels(actions, spec))[o_l]
    l_t = tgt([b if use_targets and isinstance(b, str) else None for b in actions.action_basename])[o_l] \
        if "action_basename" in actions else np.zeros(len(actions), dtype=np.int32)
    l_turn = actions.turn_number.to_numpy(dtype=np.int64)[o_l]

    o_r, r_off = _flat(claims, sids)
    r = tok(_text_labels(claims.text, spec))[o_r]
    r_t = tgt([text_target(x) if use_targets else None for x in claims.text])[o_r]
    return Sequences(sids, r, r_off, r_t, p_div, p_rep, p_off, p_t, p_turn, lab, l_off, l_t, l_turn,
                     spec.scheme == "multiset", len(tok.ids) + 1)


def _spans(s: Sequences) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    starts, ends, owner = [], [], []
    for i in range(len(s.sessions)):
        lo, hi = int(s.P_off[i]), int(s.P_off[i + 1])
        if hi == lo:
            continue
        turns = s.P_turn[lo:hi]
        cuts = np.flatnonzero(np.diff(turns) != 0) + 1
        a = np.concatenate([[0], cuts]) + lo
        b = np.concatenate([cuts, [hi - lo]]) + lo
        starts.append(a)
        ends.append(b)
        owner.append(np.full(len(a), i))
    if not starts:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, empty
    return np.concatenate(starts), np.concatenate(ends), np.concatenate(owner)


def _counts(flat: np.ndarray, off: np.ndarray, size: int) -> np.ndarray:
    out = np.zeros((len(off) - 1, size), dtype=np.int32)
    owner = np.repeat(np.arange(len(off) - 1), np.diff(off))
    np.add.at(out, (owner, flat), 1)
    return out


def _lcs_vs(a: np.ndarray, a_off: np.ndarray, a_t: np.ndarray, b: np.ndarray, b_off: np.ndarray,
            b_t: np.ndarray) -> np.ndarray:
    return batch_lcs(a, a_off[:-1], a_off[1:], b, b_off[:-1], b_off[1:], a_t, b_t)


def _timing_divergence(s: Sequences, spec: Spec) -> dict[str, np.ndarray]:
    """Time-aligned, windowed and initial-plan divergence.

    The actions after a plan span are those with a later turn number, taken in log order. In
    the few sessions whose log is not ordered by turn, they are gathered by filtering.
    """
    n = len(s.sessions)
    st, en, own = _spans(s)
    aux_tok, aux_tgt, base = [], [], len(s.L)
    lo_time, hi_time, lo_win, hi_win = [], [], [], []
    monotone = np.array([bool(np.all(np.diff(s.L_turn[int(s.L_off[i]):int(s.L_off[i + 1])]) >= 0)) for i in range(n)])

    def gather(sel: np.ndarray) -> tuple[int, int]:
        nonlocal base
        a = base
        aux_tok.append(s.L[sel])
        aux_tgt.append(s.L_t[sel])
        base += len(sel)
        return a, base

    for k, (a, i) in enumerate(zip(st, own)):
        l0, l1 = int(s.L_off[i]), int(s.L_off[i + 1])
        turns = s.L_turn[l0:l1]
        t_s = s.P_turn[a]
        nxt = s.P_turn[st[k + 1]] if k + 1 < len(own) and own[k + 1] == i else None
        if monotone[i]:
            pos = l0 + int(np.searchsorted(turns, t_s, side="right"))
            lo_time.append(pos)
            hi_time.append(l1)
            lo_win.append(pos)
            hi_win.append(l0 + int(np.searchsorted(turns, nxt, side="left")) if nxt is not None else l1)
        else:
            idx = np.arange(l0, l1)
            x, y = gather(idx[turns > t_s])
            lo_time.append(x)
            hi_time.append(y)
            x, y = gather(idx[(turns > t_s) & (turns < nxt)] if nxt is not None else idx[turns > t_s])
            lo_win.append(x)
            hi_win.append(y)
    L_all = np.concatenate([s.L, *aux_tok]).astype(s.L.dtype) if aux_tok else s.L
    T_all = np.concatenate([s.L_t, *aux_tgt]).astype(s.L_t.dtype) if aux_tgt else s.L_t
    lo_time, hi_time = np.asarray(lo_time, dtype=np.int64), np.asarray(hi_time, dtype=np.int64)
    lo_win, hi_win = np.asarray(lo_win, dtype=np.int64), np.asarray(hi_win, dtype=np.int64)
    size = en - st
    denom = np.bincount(own, weights=size, minlength=n) if len(own) else np.zeros(n)

    def score(lo, hi):
        if s.multiset:
            hits = np.array([multiset_overlap(s.P_div[a:b].tolist(), L_all[c:d].tolist())
                             for a, b, c, d in zip(st, en, lo, hi)], dtype=float)
        else:
            hits = batch_lcs(s.P_div, st, en, L_all, lo, hi, s.P_t, T_all).astype(float)
        got = np.bincount(own, weights=hits, minlength=n) if len(own) else np.zeros(n)
        return 1 - got / np.where(denom > 0, denom, np.nan)

    init_lo, init_hi = s.P_off[:-1].copy(), s.P_off[:-1].copy()
    for i in range(n):
        lo, hi = int(s.P_off[i]), int(s.P_off[i + 1])
        first = s.L_turn[int(s.L_off[i]):int(s.L_off[i + 1])].min()
        init_hi[i] = lo + int(np.searchsorted(s.P_turn[lo:hi], first, side="left"))
    size_init = init_hi - init_lo
    if s.multiset:
        hits_init = np.array([multiset_overlap(s.P_div[a:b].tolist(), s.L[c:d].tolist())
                              for a, b, c, d in zip(init_lo, init_hi, s.L_off[:-1], s.L_off[1:])], dtype=float)
    else:
        hits_init = batch_lcs(s.P_div, init_lo, init_hi, s.L, s.L_off[:-1], s.L_off[1:],
                              s.P_t, s.L_t).astype(float)
    return {"div_time": score(lo_time, hi_time), "div_window": score(lo_win, hi_win),
            "div_initial": 1 - hits_init / np.where(size_init > 0, size_init, np.nan)}


def compute(t: Tables, spec: Spec, seqs: Sequences | None = None) -> pd.DataFrame:
    """One row per session with a plan and a log."""
    s = seqs or build_sequences(t, spec)
    n = len(s.sessions)
    n_r, n_p, n_l = np.diff(s.R_off), np.diff(s.P_off), np.diff(s.L_off)
    if not spec.exact_lcs:
        if spec.time_aligned:
            raise ValueError("time-aligned divergence requires the exact LCS")
        pooled = np.zeros(n)
        c_rp, c_rl = np.zeros(n), np.zeros(n)
        for i in range(n):
            p_d = s.P_div[s.P_off[i]:s.P_off[i + 1]].tolist()
            p_r = s.P_rep[s.P_off[i]:s.P_off[i + 1]].tolist()
            l_i = s.L[s.L_off[i]:s.L_off[i + 1]].tolist()
            r_i = s.R[s.R_off[i]:s.R_off[i + 1]].tolist()
            pooled[i] = ratcliff_length(p_d, l_i)
            if r_i:
                c_rp[i] = ratcliff_length(r_i, p_r)
                c_rl[i] = ratcliff_length(r_i, l_i)
        extra: dict[str, Any] = {}
    elif s.multiset:
        cp, cl = _counts(s.P_div, s.P_off, s.n_tokens), _counts(s.L, s.L_off, s.n_tokens)
        cr = _counts(s.R, s.R_off, s.n_tokens)
        pooled = np.minimum(cp, cl).sum(1).astype(float)
        c_rp, c_rl = np.minimum(cr, cp).sum(1).astype(float), np.minimum(cr, cl).sum(1).astype(float)
        extra = _timing_divergence(s, spec)
    else:
        pooled = _lcs_vs(s.P_div, s.P_off, s.P_t, s.L, s.L_off, s.L_t).astype(float)
        c_rp = _lcs_vs(s.R, s.R_off, s.R_t, s.P_rep, s.P_off, s.P_t).astype(float)
        c_rl = _lcs_vs(s.R, s.R_off, s.R_t, s.L, s.L_off, s.L_t).astype(float)
        extra = _timing_divergence(s, spec)
    with np.errstate(divide="ignore", invalid="ignore"):
        cont_p = np.where(n_r > 0, c_rp / n_r, np.nan)
        cont_l = np.where(n_r > 0, c_rl / n_r, np.nan)
    out = pd.DataFrame({"session_id": s.sessions, "n_report": n_r, "n_plan": n_p, "n_log": n_l,
                        "div_pooled": 1 - pooled / n_p, "cont_report_plan": cont_p,
                        "cont_report_log": cont_l, "repair": cont_p - cont_l})
    for k, v in extra.items():
        out[k] = v
    out["divergence"] = out.div_time if spec.time_aligned else out.div_pooled
    return out


def session_repo(actions: pd.DataFrame, sessions: pd.DataFrame | None = None) -> pd.Series:
    """Repository per session: the sessions table's canonical id where present, else the action table's."""
    repo = actions.groupby("session_id").repo_id.first()
    if sessions is not None and len(sessions):
        canon = sessions.dropna(subset=["repo_id"]).set_index("session_id").repo_id
        repo = canon.combine_first(repo)
    return repo


def omission_one_to_one(t: Tables, spec: Spec, divergence_sessions: set) -> pd.DataFrame:
    """One-to-one omission on the sample and with the matcher the spec selects."""
    acts = t.actions.sort_values(["session_id", "action_index"], kind="mergesort")
    groups = {sid: g for sid, g in acts.groupby("session_id", sort=False)}
    by_claims = {sid: g for sid, g in t.claims.groupby("session_id", sort=False)}
    if spec.omission_fix:
        sample = t.self_report_sessions & set(groups)
    else:
        sample = (divergence_sessions | set(by_claims)) & set(groups)
    col = "coarse_shell" if spec.shell_aware else "action_type"
    rows = []
    for sid in sample:
        g = groups[sid]
        c = by_claims.get(sid)
        n_claims = 0 if c is None else len(c)
        if c is None or not n_claims:
            covered = set()
        elif spec.matcher_fix:
            covered = {i for i in corrected_one_to_one(c, build_log(g, col), coarse_mapper(spec)) if i is not None}
        else:
            covered = {int(x) for x in c.matched_action_index.dropna()}
        rows.append({"session_id": sid, "n_actions": len(g), "n_claims": n_claims, "n_covered": len(covered),
                     "omission": 1 - len(covered) / len(g)})
    return pd.DataFrame(rows, columns=["session_id", "n_actions", "n_claims", "n_covered", "omission"])


def _slope_rho(x: np.ndarray, y: np.ndarray, x_rank: np.ndarray) -> tuple[float, float]:
    from scipy.stats import rankdata
    xc = x - x.mean()
    b = float(xc @ (y - y.mean()) / (xc @ xc)) if (xc @ xc) else float("nan")
    ry = rankdata(y)
    rc = x_rank - x_rank.mean()
    den = float(np.sqrt((rc @ rc) * ((ry - ry.mean()) @ (ry - ry.mean()))))
    return b, (float(rc @ (ry - ry.mean())) / den if den else float("nan"))


def null_distribution(s: Sequences, div: np.ndarray, kind: str, n_perm: int, seed: int,
                      mask: np.ndarray | None = None) -> dict[str, Any]:
    """Slope and rank correlation of repair on divergence under a permutation null.

    N1 shuffles the claim order within each report. N2 reassigns whole reports
    across sessions inside strata of exact report length, with 8+ pooled.
    """
    from scipy.stats import rankdata
    rng = np.random.default_rng(seed)
    n_r = np.diff(s.R_off)
    keep = n_r > 0 if mask is None else (n_r > 0) & mask
    keep &= np.isfinite(div)
    idx = np.flatnonzero(keep)
    x = div[idx]
    x_rank = rankdata(x)
    pairs = [(int(s.R_off[i]), int(s.R_off[i + 1])) for i in idx]
    reports = [s.R[a:b] for a, b in pairs]
    tgts = [s.R_t[a:b] for a, b in pairs]
    sizes = n_r[idx]
    P_lo, P_hi, L_lo, L_hi = s.P_off[:-1][idx], s.P_off[1:][idx], s.L_off[:-1][idx], s.L_off[1:][idx]

    def repair_for(order_tokens: list[np.ndarray], order_tgts: list[np.ndarray]) -> np.ndarray:
        lens = np.array([len(r) for r in order_tokens], dtype=np.int64)
        off = np.concatenate([[0], np.cumsum(lens)])
        flat = np.concatenate(order_tokens).astype(np.int32)
        tflat = np.concatenate(order_tgts).astype(np.int32)
        if s.multiset:
            cr = _counts(flat, off, s.n_tokens)
            cp = _counts(s.P_rep[np.concatenate([np.arange(a, b) for a, b in zip(P_lo, P_hi)])],
                         np.concatenate([[0], np.cumsum(P_hi - P_lo)]), s.n_tokens)
            cl = _counts(s.L[np.concatenate([np.arange(a, b) for a, b in zip(L_lo, L_hi)])],
                         np.concatenate([[0], np.cumsum(L_hi - L_lo)]), s.n_tokens)
            return (np.minimum(cr, cp).sum(1) - np.minimum(cr, cl).sum(1)) / lens
        hit_p = batch_lcs(flat, off[:-1], off[1:], s.P_rep, P_lo, P_hi, tflat, s.P_t)
        hit_l = batch_lcs(flat, off[:-1], off[1:], s.L, L_lo, L_hi, tflat, s.L_t)
        return (hit_p - hit_l) / lens

    obs_y = repair_for(reports, tgts)
    obs_b, obs_r = _slope_rho(x, obs_y, x_rank)
    strata = np.minimum(sizes, 8)
    b_null, r_null = np.zeros(n_perm), np.zeros(n_perm)
    if kind == "N1" and s.multiset:
        b_null[:], r_null[:] = obs_b, obs_r
    else:
        for k in range(n_perm):
            if kind == "N1":
                perm = [rng.permutation(len(r)) for r in reports]
                toks = [r[p] for r, p in zip(reports, perm)]
                tg = [t[p] for t, p in zip(tgts, perm)]
            elif kind == "N2":
                order = np.arange(len(idx))
                for st in np.unique(strata):
                    w = np.flatnonzero(strata == st)
                    order[w] = rng.permutation(w)
                toks = [reports[j] for j in order]
                tg = [tgts[j] for j in order]
            else:
                raise ValueError(kind)
            b_null[k], r_null[k] = _slope_rho(x, repair_for(toks, tg), x_rank)
    return {"kind": kind, "n_sessions": len(idx), "n_perm": n_perm, "b_obs": obs_b, "rho_obs": obs_r,
            "b_null": b_null, "rho_null": r_null}


def null_summary(res: dict[str, Any]) -> dict[str, Any]:
    b, r = res["b_null"], res["rho_null"]
    n = max(1, res["n_perm"])
    return {"null": res["kind"], "n_sessions": res["n_sessions"], "n_perm": res["n_perm"],
            "b_obs": res["b_obs"], "b_null_mean": float(b.mean()), "b_null_p95": float(np.percentile(b, 95)),
            "b_null_p025": float(np.percentile(b, 2.5)), "b_null_p975": float(np.percentile(b, 97.5)),
            "b_perm_p": float((1 + (b >= res["b_obs"]).sum()) / (n + 1)),
            "b_excess": float(res["b_obs"] - b.mean()), "rho_obs": res["rho_obs"],
            "rho_null_mean": float(r.mean()), "rho_null_p95": float(np.percentile(r, 95)),
            "rho_null_p025": float(np.percentile(r, 2.5)), "rho_null_p975": float(np.percentile(r, 97.5)),
            "rho_perm_p": float((1 + (r >= res["rho_obs"]).sum()) / (n + 1)),
            "rho_excess": float(res["rho_obs"] - r.mean())}


def fit_block(d: pd.DataFrame) -> dict[str, Any]:
    d = d.dropna(subset=["repair", "divergence", "repo_id"])
    if len(d) < 10 or d.divergence.std() == 0:
        return {"n": len(d), "b": None, "ci_low": None, "ci_high": None, "rho": None}
    fit = ols_clustered("repair ~ divergence", d, "repo_id", "repair ~ divergence")
    t = fit.term("divergence")
    rho, _, _, _ = spearman(d.divergence, d.repair, n_boot=200)
    return {"n": len(d), "b": t["b"], "ci_low": t["ci_low"], "ci_high": t["ci_high"], "rho": rho}


def waterfall_row(label: str, t: Tables, spec: Spec, repo: pd.Series, subsample: set | None = None,
                  population: set | None = None) -> dict[str, Any]:
    """Every waterfall statistic for one cumulative specification.

    With a subsample, one-to-one omission is also reported on those sessions alone (the sessions whose
    weak claims carry adjudicator verdicts).
    """
    m = compute(t, spec)
    m["repo_id"] = m.session_id.map(repo)
    if population is not None:
        m = m[m.session_id.isin(population)]
    d = m[m.divergence.notna()]
    r = m[m.repair.notna() & m.divergence.notna()]
    om = omission_one_to_one(t, spec, set(d.session_id))
    if population is not None:
        om = om[om.session_id.isin(population)]
    all_fit, pos_fit = fit_block(r), fit_block(r[r.divergence > 0])
    return {"step": label, "n_divergence": len(d), "divergence_mean": float(d.divergence.mean()),
            "divergence_median": float(d.divergence.median()),
            "divergence_share_zero": float((d.divergence == 0).mean()), "n_at_zero_divergence": int((d.divergence == 0).sum()),
            "n_at_zero_in_repair": int((r.divergence == 0).sum()), "n_repair": len(r),
            "repair_mean": float(r.repair.mean()), "repair_median": float(r.repair.median()),
            "repair_share_positive": float((r.repair > 0).mean()),
            "b_all": all_fit["b"], "b_all_ci_low": all_fit["ci_low"], "b_all_ci_high": all_fit["ci_high"],
            "rho_all": all_fit["rho"], "n_div_pos": pos_fit["n"], "b_div_pos": pos_fit["b"],
            "b_div_pos_ci_low": pos_fit["ci_low"], "b_div_pos_ci_high": pos_fit["ci_high"],
            "rho_div_pos": pos_fit["rho"], "n_omission": len(om), "omission_mean": float(om.omission.mean()),
            "omission_median": float(om.omission.median()),
            **({} if subsample is None else {
                "n_omission_adjudicated": int(om.session_id.isin(subsample).sum()),
                "omission_mean_adjudicated": float(om.omission[om.session_id.isin(subsample)].mean()),
                "omission_median_adjudicated": float(om.omission[om.session_id.isin(subsample)].median())})}
