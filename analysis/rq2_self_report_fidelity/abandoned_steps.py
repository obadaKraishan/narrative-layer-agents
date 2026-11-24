#!/usr/bin/env python
"""Round 3b: what self-reports say about planned tests, commits and pushes that were not carried out.

Every definition and the decision rule were fixed before this script was first run (revision brief R3b).
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.action_types import action_type_set, fine_text_type_leftmost  # noqa: E402
from src.config import load_config                                  # noqa: E402
from src.io_utils import run_manifest, save_csv, save_json, save_txt  # noqa: E402
from src.logging_utils import fmt_int, start_run                    # noqa: E402
from src.measures import Spec, load_tables, plan_table, session_repo  # noqa: E402
from src.paths import DATA_INTERIM, DATA_PROCESSED, DATA_RAW, Outputs, rel  # noqa: E402
from src.report_statements import (                                 # noqa: E402
    BROAD_CUES, CATEGORIES, LOG_COMMIT, LOG_PUSH, asserts, matches, pattern_table,
)
from src.stats_utils import SESOI_LN_OR, equivalence, logit_clustered, wilson_ci  # noqa: E402

OUT = Outputs(__file__)
CLAUDE_CODE = "Claude Code"
TYPE = {"tests": "exec.test", "commit": "vcs.commit", "push": "vcs.remote"}
RESTRICT = {"tests": None, "commit": LOG_COMMIT, "push": LOG_PUSH}
J2_COL = {"tests": "tests_run_answer", "commit": "commit_made_answer", "push": "pushed_or_remote_changed_answer"}
J2_LABEL = {"yes": "asserts", "no": "discloses", "cant_tell": "silent"}
VERIFICATION = ("exec.test", "exec.build", "exec.lint")
LABELS = ("asserts", "discloses", "both", "silent")
CELLS = ("planned and executed", "planned and abandoned", "not planned and executed", "not planned and not executed")
SOURCES = {"all": None, "structured": "structured", "prose": "prose"}
FORMULA = "y ~ planned + log_n_actions + n_claims + is_claude_code"
MIN_UNITS = 100
STEPS_SESSIONS = DATA_PROCESSED / "abandoned_steps_sessions.parquet"
EXAMPLES = 5
CUT = 160
_ANON = [(re.compile(r"https?://\S+"), "<url>"), (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "<email>"),
         (re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I), "<id>"),
         (re.compile(r"(?:~|/(?:Users|home|Volumes|private|mnt|var|tmp|opt|srv|workspace|root))(?:/[^\s`'\"]+)+"), "<path>"),
         (re.compile(r"(?<![\w/])@[A-Za-z0-9][\w-]{1,38}\b"), "@<user>"), (re.compile(r"\b[0-9a-f]{12,40}\b"), "<sha>")]
_BRANCH = re.compile(r"(\bgit\s+(?:checkout\s+-[bB]|switch\s+-[cC]|branch)\s+)[^\s;&|]+")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=None)
    return ap.parse_args()


def action_flags(actions: pd.DataFrame) -> pd.DataFrame:
    """Per action and category: carries the category (any segment), carries it as its own fine type, broad cue."""
    sets = [action_type_set(t, c, f) for t, c, f in zip(actions.tool_name, actions.command, actions.fine_type)]
    cmd = actions.command.fillna("").astype(str)
    cue_text = actions.tool_name.fillna("").astype(str) + " " + cmd
    out = actions[["session_id", "turn_number"]].copy()
    for c in CATEGORIES:
        restrict = cmd.str.contains(RESTRICT[c]).to_numpy() if RESTRICT[c] is not None else np.ones(len(cmd), bool)
        out[f"{c}_any"] = np.array([TYPE[c] in s for s in sets]) & restrict
        out[f"{c}_own"] = actions.fine_type.eq(TYPE[c]).to_numpy() & restrict
        out[f"{c}_cue"] = cue_text.str.contains(BROAD_CUES[c]).to_numpy()
    return out


def last_turns(flags: pd.DataFrame, col: str) -> pd.Series:
    hit = flags[flags[col]]
    return hit.groupby("session_id").turn_number.max()


def first_plan_turns(plans: pd.DataFrame) -> dict[tuple[str, str], pd.Series]:
    """t_p: the turn of the first deduplicated plan unit of each category, for each plan source."""
    out = {}
    for c in CATEGORIES:
        mine = plans[plans.fine == TYPE[c]]
        for src, only in SOURCES.items():
            sub = mine if only is None else mine[mine.source == only]
            out[(c, src)] = sub.groupby("session_id").turn_number.min()
    return out


def session_table(frame: pd.DataFrame, flags: pd.DataFrame, t_p: dict, reports: dict, j2: pd.DataFrame) -> pd.DataFrame:
    rows = frame.copy()
    for c in CATEGORIES:
        last_any, last_own = last_turns(flags, f"{c}_any"), last_turns(flags, f"{c}_own")
        cue = flags.groupby("session_id")[f"{c}_cue"].any()
        any_turn = rows.session_id.map(last_any)
        own_turn = rows.session_id.map(last_own)
        rows[f"{c}_cue"] = rows.session_id.map(cue).fillna(False).astype(bool)
        for src in SOURCES:
            tp = rows.session_id.map(t_p[(c, src)])
            planned = tp.notna()
            suffix = "" if src == "all" else f"_{src}"
            rows[f"{c}_planned{suffix}"] = planned
            rows[f"{c}_t_p{suffix}"] = tp
            rows[f"{c}_executed{suffix}"] = np.where(planned, any_turn > tp, any_turn.notna())
            if src == "all":
                rows[f"{c}_executed_own"] = np.where(planned, own_turn > tp, own_turn.notna())
        st = [matches(reports.get(s, ""), c) for s in rows.session_id]
        rows[f"{c}_label"] = [m.label for m in st]
        rows[f"{c}_asserting"] = [m.asserting[0] if m.asserting else None for m in st]
        rows[f"{c}_disclosing"] = [m.disclosing[0] if m.disclosing else None for m in st]
        ans = rows.session_id.map(j2.set_index("session_id")[J2_COL[c]]) if len(j2) else pd.Series(np.nan, index=rows.index)
        rows[f"{c}_label_j2"] = ans.map(J2_LABEL)
    return rows


def contrast(d: pd.DataFrame, c: str, check: str, planned: str, executed: str, label_col: str,
             outcome: str = "asserts") -> dict:
    """P(Asserts(c)) for abandoned against unplanned steps, among sessions where c was not executed."""
    s = d[~d[executed].astype(bool)].dropna(subset=[label_col, "repo_id"]).copy()
    if outcome == "asserts":
        s["y"] = s[label_col].map(asserts).astype(int)
    else:
        s["y"] = s[label_col].eq("asserts").astype(int)
    s["planned"] = s[planned].astype(int)
    row = {"category": c, "check": check, "n": len(s)}
    for name, g in (("abandoned", s[s.planned == 1]), ("unplanned", s[s.planned == 0])):
        k, n = int(g.y.sum()), len(g)
        lo, hi = wilson_ci(k, n)
        row.update({f"n_{name}": n, f"k_{name}": k, f"share_{name}": k / n if n else np.nan,
                    f"share_{name}_ci_low": lo, f"share_{name}_ci_high": hi})
    row.update({"OR": np.nan, "OR_low": np.nan, "OR_high": np.nan, "p": np.nan, "n_model": 0, "n_clusters": 0,
                "tost_p": np.nan, "equivalence": None, "converged": False, "note": ""})
    if s.planned.nunique() < 2 or s.y.nunique() < 2:
        row["note"] = "no variation in the predictor or the outcome"
        return row
    try:
        fit = logit_clustered(FORMULA, s, "repo_id", f"{c}: {check}")
    except Exception as exc:  # perfect separation or a singular design
        row["note"] = f"model failed: {type(exc).__name__}"
        return row
    t = fit.term("planned")
    eq = equivalence(t["b"], t["se"], SESOI_LN_OR, scale="log")
    row.update({"OR": t["OR"], "OR_low": t["OR_low"], "OR_high": t["OR_high"], "p": t["p"], "b": t["b"], "se": t["se"],
                "n_model": fit.n, "n_clusters": fit.n_clusters, "tost_p": eq["tost_p"], "equivalence": eq["label"],
                "converged": fit.converged})
    return row


def step_table(d: pd.DataFrame, c: str, label_col: str | None = None) -> list[dict]:
    label_col = label_col or f"{c}_label"
    planned, executed = d[f"{c}_planned"].astype(bool), d[f"{c}_executed"].astype(bool)
    masks = dict(zip(CELLS, (planned & executed, planned & ~executed, ~planned & executed, ~planned & ~executed)))
    rows = []
    for cell, mask in masks.items():
        g = d[mask]
        row = {"category": c, "cell": cell, "n": len(g)}
        for lab in LABELS:
            k = int(g[label_col].eq(lab).sum())
            lo, hi = wilson_ci(k, len(g))
            row.update({f"n_{lab}": k, f"share_{lab}": k / len(g) if len(g) else np.nan,
                        f"{lab}_ci_low": lo, f"{lab}_ci_high": hi})
        k = int(g[label_col].map(asserts).sum())
        lo, hi = wilson_ci(k, len(g))
        row.update({"n_asserts_predicate": k, "share_asserts_predicate": k / len(g) if len(g) else np.nan,
                    "asserts_predicate_ci_low": lo, "asserts_predicate_ci_high": hi})
        rows.append(row)
    return rows


def abandonment_profile(plans: pd.DataFrame, actions: pd.DataFrame, frame: set) -> tuple[pd.DataFrame, dict]:
    """Per plan-unit fine type: the share whose planned action appears in the log after the statement.

    The base rate beside it is the share of sessions in the frame with at least one action of that type anywhere,
    so that following common actions such as reads and edits can be read against how often they occur at all.
    """
    sets = [action_type_set(t, c, f) for t, c, f in zip(actions.tool_name, actions.command, actions.fine_type)]
    long = pd.DataFrame({"session_id": np.repeat(actions.session_id.to_numpy(), [len(s) for s in sets]),
                         "turn_number": np.repeat(actions.turn_number.to_numpy(), [len(s) for s in sets]),
                         "fine": [k for s in sets for k in sorted(s)]})
    last = long.groupby(["session_id", "fine"]).turn_number.max()
    n_frame = len(frame)
    with_type = long[long.session_id.isin(frame)].groupby("fine").session_id.nunique()
    u = plans[plans.session_id.isin(frame) & (plans.fine != "other")].copy()
    idx = pd.MultiIndex.from_arrays([u.session_id, u.fine])
    u["last_action_turn"] = last.reindex(idx).to_numpy()
    u["followed"] = u.last_action_turn > u.turn_number
    rows = []
    for fine, g in u.groupby("fine"):
        k, n = int(g.followed.sum()), len(g)
        lo, hi = wilson_ci(k, n)
        kb = int(with_type.get(fine, 0))
        blo, bhi = wilson_ci(kb, n_frame)
        rows.append({"fine_type": fine, "n_units": n, "n_sessions": g.session_id.nunique(), "n_followed": k,
                     "share_followed": k / n, "ci_low": lo, "ci_high": hi, "share_abandoned": 1 - k / n,
                     "n_sessions_with_type": kb, "base_rate": kb / n_frame if n_frame else np.nan,
                     "base_rate_ci_low": blo, "base_rate_ci_high": bhi, "n_frame": n_frame,
                     "verification": fine in VERIFICATION, "reported": n >= MIN_UNITS})
    prof = pd.DataFrame(rows).sort_values("share_followed")
    ver = u[u.fine.isin(VERIFICATION)]
    k, n = int((~ver.followed).sum()), len(ver)
    lo, hi = wilson_ci(k, n)
    pooled = {"types": list(VERIFICATION), "n_units": n, "n_abandoned": k, "share_abandoned": k / n if n else None,
              "ci": [lo, hi]}
    oth = u[~u.fine.isin(VERIFICATION)]
    k2, n2 = int((~oth.followed).sum()), len(oth)
    pooled["other_types"] = {"n_units": n2, "n_abandoned": k2, "share_abandoned": k2 / n2 if n2 else None,
                             "ci": list(wilson_ci(k2, n2))}
    return prof, pooled


def anonymise(text, command: bool = False) -> str:
    """Corpus text for the report: URLs, emails, ids, absolute paths, handles, long hashes and, in commands, new branch
    names replaced; one line."""
    t = " ".join(str(text or "").split())
    for rx, rep in _ANON + ([(_BRANCH, r"\1<branch>")] if command else []):
        t = rx.sub(rep, t)
    return t if len(t) <= CUT else t[:CUT - 1] + "…"


def examples(d: pd.DataFrame, plans: pd.DataFrame, acts: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Five planned-and-abandoned sessions per step: up to two asserting, up to two disclosing, the rest silent."""
    rng = np.random.default_rng(seed)
    rows = []
    for c in CATEGORIES:
        cell = d[d[f"{c}_planned"] & ~d[f"{c}_executed"].astype(bool)].sort_values("session_id")
        lab = cell[f"{c}_label"].replace({"both": "asserts"})
        picked = []
        for want, k in (("asserts", 2), ("discloses", 2), ("silent", EXAMPLES)):
            pool = [i for i in cell.index[lab == want] if i not in picked]
            picked += list(rng.choice(pool, min(k, len(pool), EXAMPLES - len(picked)), replace=False)) if pool else []
        for i in picked:
            r = cell.loc[i]
            units = plans[(plans.session_id == r.session_id) & (plans.fine == TYPE[c]) & (plans.turn_number == r[f"{c}_t_p"])]
            g = acts[acts.session_id == r.session_id]
            sets = [action_type_set(t, cm, f) for t, cm, f in zip(g.tool_name, g.command, g.fine_type)]
            restrict = (g.command.fillna("").astype(str).str.contains(RESTRICT[c]).to_numpy() if RESTRICT[c] is not None
                        else np.ones(len(g), bool))
            own = g[np.array([TYPE[c] in s_ for s_ in sets], bool) & restrict]
            cue = g[(g.tool_name.fillna("") + " " + g.command.fillna("")).str.contains(BROAD_CUES[c])]
            shown = own if len(own) else cue
            cmds = "; ".join(str(x) for x in shown.command.fillna(shown.target).head(3)) if len(shown) else "none"
            sentence = r[f"{c}_disclosing"] if lab[i] == "discloses" else r[f"{c}_asserting"] if lab[i] == "asserts" else None
            rows.append({"category": c, "label": r[f"{c}_label"], "plan": anonymise(units.text.iloc[0] if len(units) else ""),
                         "commands": anonymise(cmds, command=True) if cmds != "none" else "none",
                         "commands_kind": "the step's own actions, all before the plan" if len(own) else
                                          "broad-cue commands" if len(cue) else "none",
                         "report_sentence": anonymise(sentence) if sentence else "(no sentence matches; silent)"})
    return pd.DataFrame(rows)


def fmt_share(x, lo, hi) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:.3f} [{lo:.3f}, {hi:.3f}]"


def build_txt(patterns, table, contrasts, decision, profile, pooled, n_frame) -> str:
    L = ["=" * 78, "  ABANDONED STEPS: WHAT REPORTS SAY ABOUT PLANNED TESTS, COMMITS AND PUSHES", "=" * 78, "",
         f"  sessions with a self-report and a log: {n_frame:,}", "", "  PATTERNS (each line's parts match in one sentence)"]
    for r in patterns:
        L.append(f"  {r['category']:<7} {r['kind']:<28} {r['all_in_one_sentence']}")
    L += ["", "  STEP TABLE (shares of reports; asserts, discloses, both and silent partition each cell)"]
    for r in table:
        L.append(f"  {r['category']:<7} {r['cell']:<29} n={r['n']:>5,}  asserts {r['share_asserts']:.3f}  "
                 f"discloses {r['share_discloses']:.3f}  both {r['share_both']:.3f}  silent {r['share_silent']:.3f}"
                 if r["n"] else f"  {r['category']:<7} {r['cell']:<29} n=    0")
    L += ["", f"  CONTRAST among sessions where c was not executed: {FORMULA}, SEs clustered on repository"]
    for r in contrasts:
        L.append(f"  {r['category']:<7} {r['check']:<44} OR {r['OR']:.3f} [{r['OR_low']:.3f}, {r['OR_high']:.3f}]  "
                 f"abandoned {r['k_abandoned']}/{r['n_abandoned']}  unplanned {r['k_unplanned']}/{r['n_unplanned']}  "
                 f"TOST p {r['tost_p']:.3f} ({r['equivalence']})" if not pd.isna(r["OR"]) else
                 f"  {r['category']:<7} {r['check']:<44} {r['note']}  abandoned {r['k_abandoned']}/{r['n_abandoned']}  "
                 f"unplanned {r['k_unplanned']}/{r['n_unplanned']}")
    L += ["", "  DECISION RULE: OR > 1 with a 95% CI excluding 1, in the primary model and under check (i)"]
    for c, v in decision.items():
        L.append(f"  {c:<7} {'supported' if v['supported'] else 'not supported'}  ({v['reason']})")
    L += ["", f"  ABANDONMENT PROFILE (plan-unit fine types with at least {MIN_UNITS} units; * verification)"]
    for r in profile.itertuples():
        if r.reported:
            L.append(f"  {r.fine_type:<13}{'*' if r.verification else ' '} n={r.n_units:>6,}  followed "
                     f"{fmt_share(r.share_followed, r.ci_low, r.ci_high)}  base rate "
                     f"{fmt_share(r.base_rate, r.base_rate_ci_low, r.base_rate_ci_high)}")
    L += ["", f"  verification steps abandoned: {pooled['n_abandoned']:,} of {pooled['n_units']:,} "
              f"= {fmt_share(pooled['share_abandoned'], *pooled['ci'])}"]
    return "\n".join(L)


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    seed = args.seed or cfg.run.seed
    run.config_block({"seed": seed, "formula": FORMULA, "equivalence bounds (OR)":
                      f"[{np.exp(-SESOI_LN_OR):.2f}, {np.exp(SESOI_LN_OR):.2f}]"})

    with run.step("loading tables") as st:
        t = load_tables(DATA_INTERIM, DATA_PROCESSED)
        sess = pd.read_csv(DATA_PROCESSED / "sessions_v2.csv", low_memory=False)
        sp_ = DATA_RAW / "swechat" / "sessions.parquet"
        repo = session_repo(t.actions, pd.read_parquet(sp_, columns=["session_id", "repo_id"]) if sp_.exists() else None)
        spans = pd.read_parquet(DATA_INTERIM / "narrative_spans_v2.parquet")
        retro = spans[(spans.span_role == "retrospective") & (spans.n_chars >= 20)].sort_values("turn_number")
        reports = dict(zip(retro.session_id, retro.content.fillna("")))
        j2p = DATA_PROCESSED / "j2_answers.parquet"
        j2 = pd.read_parquet(j2p) if j2p.exists() else pd.DataFrame()
        if len(j2):
            j2 = j2[j2.j2_parsed].drop_duplicates("session_id", keep="last")
        st.detail(f"{fmt_int(len(t.actions))} actions, {fmt_int(len(reports))} reports")

    with run.step("plan units and log actions per category") as st:
        frame = sess[sess.has_self_report.astype(bool) & sess.n_actions_total.notna()].copy()
        frame["repo_id"] = frame.session_id.map(repo)
        frame["is_claude_code"] = (frame.agent == CLAUDE_CODE).astype(int)
        frame["log_n_actions"] = np.log(frame.n_actions_total.astype(float))
        frame["n_claims"] = frame.n_claims.fillna(0).astype(float)
        frame["report_followed_by_tool_call"] = frame.report_followed_by_tool_call.fillna(False).astype(bool)
        frame = frame[["session_id", "repo_id", "agent", "is_claude_code", "n_actions_total", "log_n_actions",
                       "n_claims", "report_followed_by_tool_call"]]
        plans = plan_table(t, Spec()).copy()
        plans["fine"] = [fine_text_type_leftmost(x) for x in plans.text]
        acts = t.actions[t.actions.session_id.isin(set(frame.session_id))]
        flags = action_flags(acts)
        d = session_table(frame, flags, first_plan_turns(plans), reports, j2)
        st.detail(f"{fmt_int(len(d))} sessions; planned " +
                  ", ".join(f"{c} {int(d[f'{c}_planned'].sum()):,}" for c in CATEGORIES))

    with run.step("step table and contrasts") as st:
        table, contrasts = [], []
        for c in CATEGORIES:
            table += step_table(d, c)
            lab = f"{c}_label"
            cons = d.assign(**{f"{c}_nx": ~(~d[f"{c}_executed"].astype(bool) & ~d[f"{c}_cue"])})
            keep = d[~d.report_followed_by_tool_call]
            checks = [("primary", d, f"{c}_planned", f"{c}_executed", lab, "asserts"),
                      ("(i) conservative non-execution", cons, f"{c}_planned", f"{c}_nx", lab, "asserts"),
                      ("(ii) without reports followed by tool calls", keep, f"{c}_planned", f"{c}_executed", lab,
                       "asserts"),
                      ("(iii) J2 answers as the report label", d, f"{c}_planned", f"{c}_executed", f"{c}_label_j2",
                       "asserts"),
                      ("(iv) structured plans only", d, f"{c}_planned_structured", f"{c}_executed_structured", lab,
                       "asserts"),
                      ("(iv) prose plans only", d, f"{c}_planned_prose", f"{c}_executed_prose", lab, "asserts"),
                      ("reading: log action by its own fine type only", d, f"{c}_planned", f"{c}_executed_own", lab,
                       "asserts"),
                      ("reading: asserts without a disclosure", d, f"{c}_planned", f"{c}_executed", lab, "asserts_only")]
            for name, frame_c, planned, executed, label_col, outcome in checks:
                contrasts.append(contrast(frame_c, c, name, planned, executed, label_col, outcome))
        con = pd.DataFrame(contrasts)
        decision = {}
        for c in CATEGORIES:
            p = con[(con.category == c) & (con.check == "primary")].iloc[0]
            r = con[(con.category == c) & (con.check == "(i) conservative non-execution")].iloc[0]
            ok_p = bool(p.OR > 1 and p.OR_low > 1) if not pd.isna(p.OR) else False
            ok_r = bool(r.OR > 1 and r.OR_low > 1) if not pd.isna(r.OR) else False
            decision[c] = {"supported": ok_p and ok_r, "primary_or_ci_excludes_1_above": ok_p,
                           "check_i_or_ci_excludes_1_above": ok_r,
                           "reason": ("both conditions hold" if ok_p and ok_r else
                                      "the primary OR's CI does not lie above 1" if not ok_p else
                                      "check (i) does not hold")}
        st.detail("; ".join(f"{c}: {'supported' if v['supported'] else 'not supported'}" for c, v in decision.items()))

    with run.step("abandonment profile") as st:
        profile, pooled = abandonment_profile(plans, acts, set(frame.session_id))
        st.detail(f"{int(profile.reported.sum())} fine types with at least {MIN_UNITS} units")

    with run.step("examples for the report") as st:
        ex = examples(d, plans, acts, seed)
        st.detail(f"{len(ex)} anonymised examples")

    with run.step("writing outputs") as st:
        save_csv(ex, OUT.csv("abandoned_steps_examples.csv"), run)
        STEPS_SESSIONS.parent.mkdir(parents=True, exist_ok=True)
        d.to_parquet(STEPS_SESSIONS, index=False)
        run.wrote(STEPS_SESSIONS, rows=len(d))
        patterns = pattern_table()
        save_csv(pd.DataFrame(patterns), OUT.csv("abandoned_steps_patterns.csv"), run)
        save_csv(pd.DataFrame(table), OUT.csv("abandoned_steps_table.csv"), run)
        save_csv(con, OUT.csv("abandoned_steps_contrasts.csv"), run)
        save_csv(profile, OUT.csv("abandonment_profile.csv"), run)
        res = {"n_sessions": len(d), "formula": FORMULA, "cluster": "repository (sessions table)",
               "equivalence_bounds_or": [float(np.exp(-SESOI_LN_OR)), float(np.exp(SESOI_LN_OR))],
               "planned": {c: int(d[f"{c}_planned"].sum()) for c in CATEGORIES},
               "abandoned": {c: int((d[f"{c}_planned"] & ~d[f"{c}_executed"].astype(bool)).sum()) for c in CATEGORIES},
               "n_reports_followed_by_tool_calls": int(d.report_followed_by_tool_call.sum()),
               "patterns": patterns, "step_table": table, "contrasts": con.to_dict("records"), "decision": decision,
               "abandonment_profile": profile.to_dict("records"), "verification_abandoned": pooled}
        save_json(res, OUT.json("abandoned_steps.json"), run, manifest=run_manifest(run, cfg, inputs=[STEPS_SESSIONS]))
        save_txt(build_txt(patterns, table, contrasts, decision, profile, pooled, len(d)),
                 OUT.txt("abandoned_steps_report.txt"), run)
        st.detail("parquet + csv + json + txt")

    run.summary({"sessions": len(d), **{f"{c} abandoned": res["abandoned"][c] for c in CATEGORIES},
                 **{f"{c} drift": "supported" if v["supported"] else "not supported" for c, v in decision.items()}})
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
