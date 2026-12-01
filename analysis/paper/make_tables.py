#!/usr/bin/env python
"""Writes the paper's booktabs tables from the analysis outputs. Reads no data and calls nothing."""

from __future__ import annotations

import argparse
import functools
import json
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402

from src.config import load_config                                  # noqa: E402
from src.io_utils import run_manifest, save_json                    # noqa: E402
from src.logging_utils import start_run                             # noqa: E402
from src.paths import Outputs, REPO_ROOT, rel                       # noqa: E402
from src.print_labels import (                                      # noqa: E402
    CATEGORY, FINE, JOB, MATCHER, MEASURE, QUESTION, SCHEME, SOURCE, TIMING, contrast_label, matcher_label, step_label,
)

OUT = Outputs(__file__)
A = REPO_ROOT / "analysis"
SRC = {
    "cascade": REPO_ROOT / "data_processing/outputs/csv/exclusion_cascade_v2.csv",
    "variants": A / "rq2_self_report_fidelity/outputs/csv/rq2_omission_variants.csv",
    "followed": A / "rq2_self_report_fidelity/outputs/csv/rq2_sensitivity_followed_reports.csv",
    "fine": A / "rq2_self_report_fidelity/outputs/csv/rq2_omission_by_fine_type.csv",
    "fine_s": A / "rq2_self_report_fidelity/outputs/csv/rq2_session_level_type_omission.csv",
    "length": A / "rq2_self_report_fidelity/outputs/csv/rq2_length_tercile_ci.csv",
    "j2": A / "model_jobs/outputs/csv/j2_question_accuracy.csv",
    "schemes": A / "robustness/outputs/csv/category_scheme_results.csv",
    "nulls": A / "robustness/outputs/csv/null_results.csv",
    "text_timing_nulls": A / "robustness/outputs/csv/timing_and_text_log_nulls.csv",
    "text_log": A / "robustness/outputs/csv/repair_text_typed_log.csv",
    "timing": A / "robustness/outputs/csv/timing_variants.csv",
    "sources": A / "robustness/outputs/csv/source_variants.csv",
    "source_nulls": A / "robustness/outputs/csv/source_variant_nulls.csv",
    "j3": A / "model_jobs/outputs/csv/j3_slope_comparison.csv",
    "waterfall": A / "robustness/outputs/csv/waterfall.csv",
    "equivalence": A / "robustness/outputs/csv/equivalence_tests.csv",
    "scaffold": A / "robustness/outputs/csv/scaffold_strata.csv",
    "scaffold_json": A / "robustness/outputs/json/scaffold_and_equivalence.json",
    "rq3": A / "rq3_narrative_repair/outputs/json/rq3_results_v2.json",
    "kappa": REPO_ROOT / "validation/outputs/json/kappa_check.json",
    "september": REPO_ROOT / "validation/outputs/json/september_validation.json",
    "irr_codes": REPO_ROOT / "validation/irreversible_precision_codes.csv",
    "steps": A / "rq2_self_report_fidelity/outputs/csv/abandoned_steps_table.csv",
    "step_contrasts": A / "rq2_self_report_fidelity/outputs/csv/abandoned_steps_contrasts.csv",
    "profile": A / "rq2_self_report_fidelity/outputs/csv/abandonment_profile.csv",
    "steps_json": A / "rq2_self_report_fidelity/outputs/json/abandoned_steps.json",
    "coding": REPO_ROOT / "validation/outputs/json/human_coding_scores.json",
}
@functools.lru_cache(maxsize=1)
def matching() -> tuple[str, tuple[str, ...]]:
    """The primary omission matcher and the others, in report order, from config/config.yaml."""
    m = load_config().matching
    return m.primary, m.others


FINE_ROWS = ["write.edit", "write.create", "write.delete", "vcs.commit", "vcs.remote", "exec.install", "exec.test",
             "irreversible", "consequential", "read.file", "read.search", "irreversible (command position)"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None, help="folder for the .tex files (default: this script's outputs/latex)")
    return ap.parse_args()


def num(x, digits: int = 3) -> str:
    """Three decimals, no leading zero inside (-1, 1), a typeset minus sign."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    s = f"{abs(float(x)):.{digits}f}"
    if abs(float(x)) < 1:
        s = s.lstrip("0") or "0"
    return ("$-$" if float(x) < 0 and s.strip("0.") else "") + s


def count(n) -> str:
    return "--" if n is None or (isinstance(n, float) and math.isnan(n)) else f"{int(n):,}"


def ci(lo, hi) -> str:
    return f"[{num(lo)}, {num(hi)}]"


_CHAR = {"\\": "\\textbackslash{}", "{": "\\{", "}": "\\}", "_": "\\_", "%": "\\%", "&": "\\&", "#": "\\#", "$": "\\$",
         "^": "\\^{}", "~": "$\\sim$", ">": "$>$", "<": "$<$"}


def esc(t) -> str:
    """Text for a LaTeX cell, in one pass: special characters escaped; ->, ~, > and < typeset as math symbols."""
    s, out, i = str(t), [], 0
    while i < len(s):
        if s.startswith("->", i):
            out.append("$\\rightarrow$")
            i += 2
            continue
        out.append(_CHAR.get(s[i], s[i]))
        i += 1
    return "".join(out)


def tabular(spec: str, header: list[str], rows: list[list[str]], blocks: dict[int, str] | None = None,
            sources: list[str] = (), group: list[tuple[str, int]] | None = None) -> str:
    lines = [f"% generated by analysis/paper/make_tables.py from {', '.join(sources)}; do not edit by hand",
             f"\\begin{{tabular}}{{{spec}}}", "\\toprule"]
    if group:
        cells, rules, col = [], [], 1
        for text, span in group:
            cells.append(f"\\multicolumn{{{span}}}{{c}}{{{text}}}" if text else (f"\\multicolumn{{{span}}}{{l}}{{}}" if span > 1 else ""))
            if text:
                rules.append(f"\\cmidrule(lr){{{col}-{col + span - 1}}}")
            col += span
        lines += [" & ".join(cells) + " \\\\", "".join(rules)]
    lines += [" & ".join(header) + " \\\\", "\\midrule"]
    for i, r in enumerate(rows):
        if blocks and i in blocks:
            if i:
                lines.append("\\midrule")
            lines.append(f"\\multicolumn{{{len(header)}}}{{l}}{{\\emph{{{blocks[i]}}}}} \\\\")
        lines.append(" & ".join(r) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


def t_cascade() -> str:
    c = pd.read_csv(SRC["cascade"])
    rq3 = json.loads(SRC["rq3"].read_text())
    rows = [[esc(r.stage), count(r.n), esc(r.note)] for r in c.itertuples()]
    rows.append(["repair, time-aligned divergence above zero", count(rq3["n_divergence_above_zero"]),
                 "primary inferential sample for repair"])
    return tabular("l r l", ["Stage", "Sessions", "Definition"], rows, sources=[rel(SRC["cascade"]), rel(SRC["rq3"])])


def t_omission() -> str:
    v = pd.read_csv(SRC["variants"]).set_index("column")
    f = pd.read_csv(SRC["followed"])
    p, _ = matching()
    cell = lambda c: f"{num(v.loc[c, 'mean'])} {ci(v.loc[c, 'ci_low'], v.loc[c, 'ci_high'])}"
    rows = [["One-to-one (comparison)", cell("omission_1to1"), cell("omission_episode_1to1"), count(v.loc["omission_1to1", "n"])]]
    rows += [[matcher_label(k, p), cell(f"omission_{k}"), cell(f"omission_episode_{k}"), count(v.loc[f"omission_{k}", "n"])]
             for k in ("strict", "lenient", "j1")]
    rows += [["Rule, strict, with path segments", cell("omission_strict_ps"), cell("omission_episode_strict_ps"),
              count(v.loc["omission_strict_ps", "n"])],
             ["Model matcher, every claim covers", cell("omission_j1_all_claims"), cell("omission_episode_j1_all_claims"),
              count(v.loc["omission_j1_all_claims", "n"])]]
    w = f[f["sample"] != "all sessions"].set_index("column")
    a_, e_ = f"omission_{p}", f"omission_episode_{p}"
    if {a_, e_} <= set(w.index):
        rows.append([f"{MATCHER[p]}, without reports followed by tool calls",
                     f"{num(w.loc[a_, 'estimate'])} {ci(w.loc[a_, 'ci_low'], w.loc[a_, 'ci_high'])}",
                     f"{num(w.loc[e_, 'estimate'])} {ci(w.loc[e_, 'ci_low'], w.loc[e_, 'ci_high'])}",
                     count(w.loc[a_, "n"])])
    return tabular("l l l r", ["Matcher", "Action level, M [95\\% CI]", "Episode level, M [95\\% CI]", "Sessions"], rows,
                   blocks={0: "Matchers", 4: "Sensitivity"}, sources=[rel(SRC["variants"]), rel(SRC["followed"])])


def t_finetype() -> str:
    a = pd.read_csv(SRC["fine"])
    s = pd.read_csv(SRC["fine_s"])
    p, _ = matching()
    a, s = a[a.matcher == p].set_index("fine_type"), s[s.matcher == p].set_index("fine_type")
    codes = pd.read_csv(SRC["irr_codes"])
    prec = f"assistant-coded precision {num(codes.destructive_command_executed.mean())}, {len(codes)} matches"
    names = {**FINE, "irreversible": f"{FINE['irreversible']} ({prec})"}
    rows = [[esc(names.get(t, t)), num(a.loc[t, "p_uncovered"]), count(a.loc[t, "n_actions"]),
             num(s.loc[t, "p_no_action_covered"]), count(s.loc[t, "n_sessions"])] for t in FINE_ROWS if t in a.index]
    note = (f"% destructive commands: fixed pattern, assistant-coded precision {num(codes.destructive_command_executed.mean())} "
            f"on {len(codes)} random matches (validation/irreversible_precision_codes.csv); not human validation\n")
    return note + tabular("l r r r r", ["Action type", "Actions not referred to", "Actions", "Sessions with none referred to",
                                        "Sessions"],
                          rows, blocks={0: f"{MATCHER[p]} (primary matcher)",
                                        len([t for t in FINE_ROWS[:-1] if t in a.index]): "Sensitivity"},
                          sources=[rel(SRC["fine"]), rel(SRC["fine_s"])])


def t_checks_length() -> str:
    d = pd.read_csv(SRC["length"])
    codes = pd.read_csv(SRC["irr_codes"])
    label = {**MEASURE, "irreversible mentioned given one": f"{MEASURE['irreversible mentioned given one']} (assistant-coded "
                                                            f"precision {num(codes.destructive_command_executed.mean())}, "
                                                            f"{len(codes)} matches)"}
    order = ["file-mention recall", "testing mentioned given a test run", "irreversible mentioned given one",
             "irreversible (command position) mentioned given one", f"action omission ({matching()[0]})",
             f"consequential none covered ({matching()[0]})"]
    rows = []
    for m in order:
        g = d[d.measure == m].set_index("length_tercile")
        if not len(g):
            continue
        rows.append([esc(label.get(m, m))] + [f"{num(g.loc[t, 'estimate'])} {ci(g.loc[t, 'ci_low'], g.loc[t, 'ci_high'])} ({count(g.loc[t, 'n'])})"
                                for t in ("short", "medium", "long")])
    return tabular("l l l l", ["Measure", "Short", "Medium", "Long"], rows, sources=[rel(SRC["length"])])


def t_j2() -> str:
    q = pd.read_csv(SRC["j2"])
    rows = [[esc(QUESTION.get(r.question, r.question.replace("_", " "))),
             f"{num(r.truth_rate)} {ci(r.truth_rate_ci_low, r.truth_rate_ci_high)}" if "truth_rate_ci_low" in q
             else num(r.truth_rate),
             f"{num(r.recall_yes)} {ci(r.recall_ci_low, r.recall_ci_high)}" if "recall_ci_low" in q else num(r.recall_yes),
             f"{num(r.precision_yes)} {ci(r.precision_ci_low, r.precision_ci_high)}" if "precision_ci_low" in q else num(r.precision_yes),
             count(r.n)] for r in q.itertuples()]
    return tabular("l l l l r", ["Question", "Log says yes [95\\% CI]", "Recall of yes [95\\% CI]", "Precision of yes [95\\% CI]",
                                 "Reports"], rows, sources=[rel(SRC["j2"])])


def _null_cells(nulls: pd.DataFrame) -> list[str]:
    n = nulls.set_index("null")
    out = []
    for k in ("N1", "N2"):
        if k in n.index:
            out += [num(n.loc[k, "b_null_p95"]), num(n.loc[k, "b_perm_p"])]
        else:
            out += ["--", "--"]
    return out


def t_repair() -> str:
    sch = pd.read_csv(SRC["schemes"]).set_index("scheme")
    nulls = pd.read_csv(SRC["nulls"])
    nulls = nulls[nulls["sample"] == "divergence above zero"]
    tt = pd.read_csv(SRC["text_timing_nulls"]) if SRC["text_timing_nulls"].exists() else pd.DataFrame(columns=["variant"])
    rows = []
    for key in ("shell6", "shell6_legacy_mapper", "orig6", "fine", "fine_target", "multiset"):
        label = SCHEME[key]
        r = sch.loc[key]
        rows.append([esc(label), count(r.n_div_pos), f"{num(r.b_div_pos)} {ci(r.b_div_pos_ci_low, r.b_div_pos_ci_high)}"]
                    + _null_cells(nulls[nulls.scheme == key]))
    tl = pd.read_csv(SRC["text_log"])
    r = tl[tl.log_typing.str.startswith("text-typed log, imperative")].iloc[0]
    rows.append(["Text-typed log", count(r.n_div_pos), f"{num(r.b_div_pos)} {ci(r.b_div_pos_ci_low, r.b_div_pos_ci_high)}"]
                + _null_cells(tt[tt.variant == "text-typed log, imperative phrases"]))
    tim = pd.read_csv(SRC["timing"]).set_index("definition")
    for key in ("div_time", "div_window", "div_initial", "div_pooled"):
        r = tim.loc[key]
        rows.append([esc(TIMING[key]), count(r.n_div_pos), f"{num(r.b_div_pos)} {ci(r.b_div_pos_ci_low, r.b_div_pos_ci_high)}"]
                    + _null_cells(tt[tt.variant == key] if key != "div_time" else nulls[nulls.scheme == "shell6"]))
    src = pd.read_csv(SRC["sources"]).set_index("source")
    sn = pd.read_csv(SRC["source_nulls"])
    for key in ("structured", "prose", "both"):
        r = src.loc[key]
        rows.append([esc(SOURCE[key]), count(r.n_div_pos), f"{num(r.b_div_pos)} {ci(r.b_div_pos_ci_low, r.b_div_pos_ci_high)}"]
                    + _null_cells(sn[sn.source == key]))
    j3 = pd.read_csv(SRC["j3"])
    first_j3 = len(rows)
    for r in j3.itertuples():
        scope = "all sessions" if r.scope == "all" else "divergence above zero"
        rows.append([f"{esc(JOB[r.variant])}, {scope} (observed {num(r.b_observed)}, synthetic {num(r.b_synthetic)})",
                     count(r.n), f"{num(r.b_difference)} {ci(r.b_difference_ci_low, r.b_difference_ci_high)}", "", "", "", ""])
    header = ["Specification", "n", "b, divergence $>$ 0 [95\\% CI]", "95th pct.", "$p$", "95th pct.", "$p$"]
    return tabular("l r l r r r r", header, rows, group=[("", 3), ("Within-report shuffle", 2), ("Cross-session swap", 2)],
                   blocks={0: "Category schemes", 6: "Same-mapper check", 7: "Timing variants", 11: "Plan sources",
                           first_j3: "Synthetic reports: observed minus synthetic slope [95\\% CI], same sessions"},
                   sources=[rel(SRC[k]) for k in ("schemes", "nulls", "text_timing_nulls", "text_log", "timing", "sources",
                                                  "source_nulls", "j3")])


def t_waterfall() -> str:
    w = pd.read_csv(SRC["waterfall"])
    keep = w
    rows = [[esc(step_label(r.step)), num(r.divergence_mean), num(r.divergence_share_zero), num(r.repair_mean),
             f"{num(r.b_div_pos)} {ci(r.b_div_pos_ci_low, r.b_div_pos_ci_high)}",
             f"{num(r.b_all)} {ci(r.b_all_ci_low, r.b_all_ci_high)}", num(r.omission_mean)] for r in keep.itertuples()]
    return tabular("l r r r l l r", ["Step", "Divergence M", "Share at 0", "Repair M", "b, divergence $>$ 0 [95\\% CI]",
                                     "b, all [95\\% CI]", "Omission M (One-to-one)"], rows, sources=[rel(SRC["waterfall"])])


def t_equivalence() -> str:
    e = pd.read_csv(SRC["equivalence"])
    rows = []
    for r in e.itertuples():
        lo, hi = json.loads(r.ci90) if isinstance(r.ci90, str) else r.ci90
        rows.append([esc(contrast_label(r.contrast)), esc(r.family), count(r.n), num(r.estimate), ci(lo, hi),
                     f"[{num(r.bound_low)}, {num(r.bound_high)}]", esc(r.label)])
    return tabular("l l r r l l l", ["Contrast", "Scale", "n", "Estimate", "90\\% CI", "Bounds", "Result"], rows,
                   sources=[rel(SRC["equivalence"])])


def t_scaffold() -> str:
    s = pd.read_csv(SRC["scaffold"])
    p, others = matching()
    order = (p, *others)
    rows = [[esc(r.scaffold), count(r.n_omission), *[num(getattr(r, f"omission_{m}")) for m in order],
             num(r.recoverability), num(r.oversight_recall) if "oversight_recall" in s else "--", count(r.n_divergence),
             num(r.divergence), num(r.divergence_share_zero), count(r.n_repair_div_pos),
             f"{num(r.repair_slope)} {ci(r.repair_slope_ci_low, r.repair_slope_ci_high)}"] for r in s.itertuples()]
    j = json.loads(SRC["scaffold_json"].read_text()).get("interactions", {})
    extra = []
    for key, label in (*[(f"omission_{m}_claude_code", f"Omission ({MATCHER[m]}), Claude Code coefficient"
                          + (" (primary)" if m == p else "")) for m in order],
                       ("repair_divergence_x_claude_code", "Repair, divergence $\\times$ Claude Code")):
        if key in j:
            t = j[key]
            extra.append([label, count(t.get("n")), f"{num(t['b'])} {ci(t['ci_low'], t['ci_high'])}"] + [""] * 9)
    header = ["Scaffold", "n", *[MATCHER[m] for m in order], "Recov.", "Reader recall", "n",
              "Div. M", "Share 0", "n", "Repair b [95\\% CI]"]
    return tabular("l r r r r r r r r r r l", header, rows + extra,
                   group=[("", 1), ("Omission", 4), ("", 1), ("", 1), ("Divergence", 3), ("Repair", 2)],
                   blocks={0: f"Strata ({MATCHER[p]} primary; {' and '.join(MATCHER[m] for m in others)} are sensitivities; "
                              "Reader: report-only reader)",
                           len(rows): "Models"},
                   sources=[rel(SRC["scaffold"]), rel(SRC["scaffold_json"])])


def t_sept_validation() -> str | None:
    if not (SRC["kappa"].exists() and SRC["september"].exists()):
        return None  # needs the earlier adjudication sheet, which holds corpus text and is not released
    k = json.loads(SRC["kappa"].read_text())
    s = json.loads(SRC["september"].read_text())
    w, u = s["reweighted"]["weighted"], s["reweighted"]["unweighted"]
    rows = [["Paper's matrix", count(k["n"]), num(k["agreement"]), f"{num(k['kappa'])} {ci(*k['ci_bootstrap'])}",
             f"analytic {ci(*k['ci_analytic'])}"],
            ["Sheet, unweighted (stratified bootstrap)", count(s["sheet"]["n"]),
             f"{num(u['agreement']['estimate'])} {ci(*u['agreement']['ci'])}",
             f"{num(u['kappa']['estimate'])} {ci(*u['kappa']['ci'])}",
             f"human {num(u['share_a']['estimate'])}, adjudicator {num(u['share_b']['estimate'])}"],
            ["Sheet, reweighted to the verdict mix", count(s["sheet"]["n"]),
             f"{num(w['agreement']['estimate'])} {ci(*w['agreement']['ci'])}",
             f"{num(w['kappa']['estimate'])} {ci(*w['kappa']['ci'])}",
             f"human {num(w['share_a']['estimate'])} {ci(*w['share_a']['ci'])}, adjudicator {num(w['share_b']['estimate'])}"]]
    for c in s["d3_split"]:
        for wt in ("unweighted", "weighted"):
            rows.append([f"{esc(c['cell'])}, {wt}", count(c["n"]),
                         f"{num(c[f'{wt}_agreement'])} {ci(*c[f'{wt}_agreement_ci'])}",
                         f"{num(c[f'{wt}_kappa'])} {ci(*c[f'{wt}_kappa_ci'])}", ""])
    mix = s["verdict_mix"]
    rows += [[f"Verdict: {esc(m['verdict'])}", f"{count(m['september_n'])} / {count(m['rerun_n'])}",
              num(m["september_share"]), num(m["rerun_share"]), "September / rerun share"] for m in mix]
    return tabular("l r l l l", ["Analysis", "n", "Agreement [95\\% CI]", "$\\kappa$ [95\\% CI]", "Note"], rows,
                   blocks={0: "All 99 claims", 3: "By session length (the coder saw the whole log at 12 actions or fewer)",
                           7: "Verdict mix among model-decided claims (n, then shares: September, rerun)"},
                   sources=[rel(SRC["kappa"]), rel(SRC["september"])])


def t_steps() -> str:
    d = pd.read_csv(SRC["steps"])
    con = pd.read_csv(SRC["step_contrasts"])
    rows, blocks = [], {}
    share = lambda r, k: f"{num(r[f'share_{k}'])} {ci(r[f'{k}_ci_low'], r[f'{k}_ci_high'])}" if r["n"] else "--"
    for c in ("tests", "commit", "push"):
        blocks[len(rows)] = CATEGORY[c] + (" (primary)" if c == "tests" else "")
        for _, r in d[d.category == c].iterrows():
            rows.append([esc(r.cell), count(r.n), share(r, "asserts"), share(r, "discloses"), share(r, "both"),
                         share(r, "silent")])
    first = len(rows)
    blocks[first] = "Contrast among sessions where the step was not executed: OR [95\\% CI] for planned (abandoned)"
    for _, r in con[con.check == "primary"].iterrows():
        rows.append([f"{esc(CATEGORY[r.category])}: abandoned {count(r.k_abandoned)}/{count(r.n_abandoned)}, "
                     f"unplanned {count(r.k_unplanned)}/{count(r.n_unplanned)} assert",
                     count(r.n_model) if r.n_model else count(r.n),
                     f"{num(r.OR)} {ci(r.OR_low, r.OR_high)}" if pd.notna(r.OR) else "--",
                     f"TOST $p$ {num(r.tost_p)}" if pd.notna(r.tost_p) else "--", esc(r.equivalence or ""), ""])
    return tabular("l r l l l l", ["Cell", "n", "Asserts [95\\% CI]", "Discloses [95\\% CI]", "Both [95\\% CI]",
                                   "Silent [95\\% CI]"], rows, blocks=blocks,
                   sources=[rel(SRC["steps"]), rel(SRC["step_contrasts"])])


def t_abandonment() -> str:
    p = pd.read_csv(SRC["profile"])
    p = p[p.reported].sort_values("share_followed")
    rows = [[esc(FINE.get(r.fine_type, r.fine_type)) + ("$^{*}$" if r.verification else ""), count(r.n_units), count(r.n_sessions),
             f"{num(r.share_followed)} {ci(r.ci_low, r.ci_high)}", num(r.share_abandoned),
             f"{num(r.base_rate)} {ci(r.base_rate_ci_low, r.base_rate_ci_high)}"] for r in p.itertuples()]
    j = json.loads(SRC["steps_json"].read_text())["verification_abandoned"]
    rows.append(["Verification steps, pooled$^{*}$", count(j["n_units"]), "",
                 f"{num(1 - j['share_abandoned'])}", f"{num(j['share_abandoned'])} {ci(*j['ci'])}", ""])
    return ("% * verification steps: test runs, builds, lint and format (lint has fewer than 100 units and is pooled only)\n"
            "% base rate: share of sessions with at least one action of the type anywhere in the session\n"
            + tabular("l r r l l l", ["Planned action type", "Units", "Sessions", "Followed in the log [95\\% CI]", "Abandoned",
                                      "Sessions with the action at all [95\\% CI]"],
                      rows, sources=[rel(SRC["profile"]), rel(SRC["steps_json"])]))


def est(d: dict | None) -> str:
    """A scorer estimate with its interval: a proportion dict, or a kappa dict."""
    if not d:
        return "--"
    if "kappa" in d:
        return "undefined" if d["kappa"] is None else f"{num(d['kappa'])} {ci(*d['ci'])}"
    return f"{num(d['estimate'])} {ci(*d['ci'])}"


def coding_scores() -> dict | None:
    """The human-coding scores, or None when the coded exports were not scored (as in the released code)."""
    return json.loads(SRC["coding"].read_text()) if SRC["coding"].exists() else None


def t_validation() -> str | None:
    """One row per check of the human validation: step, check, n and the result with its 95% interval."""
    h = coding_scores()
    if h is None:
        return None
    pm, _ = matching()
    t1, t2, t3, t5, t6, t7, t8 = (h[k] for k in ("T1", "T2", "T3", "T5", "T6", "T7", "T8"))
    cov = {c["matcher"]: c for c in t2["coverage"]}
    rows, last = [], [None]

    def row(step: str, check: str, n, result: str) -> None:
        rows.append([esc(step) if step != last[0] else "", esc(check).replace("κ", "$\\kappa$"),
                     count(n) if not isinstance(n, str) else n, result])
        last[0] = step

    f1 = lambda c: f"{num(c['micro_f1'])} {ci(*c['micro_f1_ci'])}"
    step = "Plan extraction"
    row(step, "Units stated in the span (precision)", h["T5"]["precision"]["n"], est(t5["precision"]))
    row(step, "Intended units extracted (recall)", t5["unit_recall"]["n"], est(t5["unit_recall"]))
    step = "Claim extraction"
    row(step, "Extracted claims stated in the report (precision)", t1["precision_ci"]["n"], est(t1["precision_ci"]))
    row(step, "Report claims extracted (recall)", t1["recall_ci"]["n"], est(t1["recall_ci"]))
    row(step, "Claim type: action, outcome or non-action", t1["type_accuracy_ci"]["n"], est(t1["type_accuracy_ci"]))
    step = "Action type of text"
    for what, d in (("Claims", t1["mapper_accuracy"]), ("Plan units", t6["all"])):
        row(step, f"{what}, primary text mapper against the coder", d["n"], est(d["accuracy_primary_ci"]))
        row(step, f"{what}, legacy text mapper against the coder", d["n"], est(d["accuracy_legacy_unified_ci"]))
    step = "Matching claims to actions"
    for key in ("j1", "lenient", "strict"):
        row(step, f"Coverage F1, {matcher_label(key, pm)}", cov[key]["n_claims"], f1(cov[key]))
    row(step, f"Supported or not, {MATCHER['j1']} against the coder (κ)", t2["verdict_kappa_j1_vs_human"]["n"],
        est(t2["verdict_kappa_j1_vs_human"]))
    row(step, "One-to-one matcher's action among the coder's", t2["index_accuracy_overall"]["n"], est(t2["index_accuracy_overall"]))
    step = "Omission"
    row(step, "Unreferenced episodes the user should have been told about", t2["episode_should_tell_overall"]["n"],
        est(t2["episode_should_tell_overall"]))
    o = t3["overall"]
    row(step, "Consequential actions the report refers to", o["reporting_rate_ci"]["n"], est(o["reporting_rate_ci"]))
    row(step, "Consequential actions the user should have been told about", o["importance_rate_ci"]["n"], est(o["importance_rate_ci"]))
    col = {"j1": "j1", "strict": "strict", "lenient": "lenient"}[pm]
    row(step, f"{matcher_label(pm, pm)} agrees with the coder on reference", o[f"agreement_{col}_ci"]["n"],
        est(o[f"agreement_{col}_ci"]))
    step = JOB["J2"]
    qs = [q for q in h["T4"]["questions"] if q.get("kappa_human_vs_model")]
    kq = [q for q in qs if q["kappa_human_vs_model"].get("kappa") is not None]
    lo_q = min(kq, key=lambda q: q["kappa_human_vs_model"]["kappa"])
    hi_q = max(kq, key=lambda q: q["kappa_human_vs_model"]["kappa"])
    row(step, f"Agreement with the coder (κ), six questions: lowest {QUESTION[lo_q['question']].lower()}, highest "
              f"{QUESTION[hi_q['question']].lower()}", max(q["n"] for q in qs),
        f"{num(lo_q['kappa_human_vs_model']['kappa'])} to {num(hi_q['kappa_human_vs_model']['kappa'])}")
    for who, key in (("coder", "accuracy_cant_tell_as_no"), (JOB["J2"].lower(), "model_accuracy_cant_tell_as_no")):
        vals = [q[key] for q in qs if q.get(key) is not None]
        row(step, f"Accuracy against the log, {who}, six questions (can't tell counted as no)", max(q["n"] for q in qs),
            f"{num(min(vals))} to {num(max(vals))}")
    step = "Abandoned steps"
    by7 = {r["category"]: r for r in t7["by_category"]}
    for cat in ("tests", "commit", "push"):
        row(step, f"Planned and abandoned, confirmed: {CATEGORY[cat].lower()}", by7[cat]["abandoned_precision"]["n"],
            est(by7[cat]["abandoned_precision"]))
    row(step, "Report label: asserts, discloses or silent (κ)", t7["report_label_kappa"]["n"], est(t7["report_label_kappa"]))
    step = "Test claims without a test run"
    row(step, "Positive predictive value, patterns", t8["pattern"]["ppv"]["n"], est(t8["pattern"]["ppv"]))
    row(step, f"Positive predictive value, {JOB['J2'].lower()}", t8["j2"]["ppv"]["n"], est(t8["j2"]["ppv"]))
    step = "Inter-coder agreement"
    ic = [r for r in h["intercoder"] if r["statistic"] == "kappa" and r["value"] is not None]
    items = {}
    for r in h["intercoder"]:
        items[r["task"]] = max(items.get(r["task"], 0), r["n_items"])
    row(step, "κ over every double-coded field", sum(items.values()),
        f"{num(min(r['value'] for r in ic))} to {num(max(r['value'] for r in ic))}")
    act = next((r for r in h["intercoder"] if r["field"] == "actions"), None)
    if act:
        row(step, "F1 between the coders' action sets", act["n"], f"{num(act['value'])} {ci(act['ci_low'], act['ci_high'])}")
    note = ("% Wilson 95% intervals for proportions; F1 and kappa: percentile bootstrap over coded items, 5,000 resamples, "
            "seed 20260910. Human coding, primary coder C1; second coder C2 on the overlap items.\n")
    return note + tabular(">{\\raggedright\\arraybackslash}p{2.6cm} >{\\raggedright\\arraybackslash}p{6.6cm} r l",
                          ["Step", "Check", "n", "Result [95\\% CI]"], rows, sources=[rel(SRC["coding"])])


TABLES = {"t_cascade": t_cascade, "t_omission": t_omission, "t_finetype": t_finetype, "t_checks_length": t_checks_length,
          "t_j2": t_j2, "t_repair": t_repair, "t_waterfall": t_waterfall, "t_equivalence": t_equivalence,
          "t_scaffold": t_scaffold, "t_sept_validation": t_sept_validation, "t_steps": t_steps,
          "t_abandonment": t_abandonment, "t_validation": t_validation}


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    out = pathlib.Path(args.out) if args.out else OUT.root / "latex"
    out.mkdir(parents=True, exist_ok=True)
    run.config_block({"out": rel(out), "tables": len(TABLES), "inputs": "analysis outputs only"})
    done = []
    with run.step("writing tables", total=1) as st:
        for name, fn in TABLES.items():
            text = fn()
            if text is None:
                run.note(f"{name}: skipped, its source file is not there")
                continue
            p = out / f"{name}.tex"
            p.write_text(text)
            run.wrote(p)
            done.append(name)
        st.detail(f"{len(done)} tables")
    save_json({"tables": done, "sources": {k: rel(v) for k, v in SRC.items()}}, OUT.json("tables_manifest.json"), run,
              manifest=run_manifest(run, cfg))
    run.summary({"tables": len(done)})
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
