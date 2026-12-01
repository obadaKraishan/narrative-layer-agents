#!/usr/bin/env python
"""Draws the paper's figures from the analysis outputs: vector PDF, serif type, readable in grayscale."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import load_config                                  # noqa: E402
from src.io_utils import run_manifest, save_csv, save_json          # noqa: E402
from src.logging_utils import start_run                             # noqa: E402
from src.paths import Outputs, REPO_ROOT, rel                       # noqa: E402
from src.print_labels import CATEGORY, FINE, MATCHER, MEASURE, NULL, matcher_label, step_label  # noqa: E402
from src.stats_utils import wilson_ci                               # noqa: E402

OUT = Outputs(__file__)
A = REPO_ROOT / "analysis"
WIDTH = 6.5
FINE_ROWS = ["write.edit", "write.create", "write.delete", "vcs.commit", "vcs.remote", "exec.install", "exec.test",
             "irreversible", "consequential", "read.file", "read.search"]
STEPS = ["0 ", "1 ", "2a ", "2b ", "3 ", "4 ", "7 ", "8 "]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None, help="folder for the paper's figures (default: this script's outputs/figures)")
    ap.add_argument("--supplement-out", default=None,
                    help="folder for the supplement's figures (default: a supplement folder beside --out)")
    return ap.parse_args()


def style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 150,
        "figure.constrained_layout.use": True})


def moved(a: float, b: float) -> str:
    return "rises" if b > a else "falls" if b < a else "stays"


def panel(ax, letter: str) -> None:
    ax.text(-0.02, 1.02, f"({letter})", transform=ax.transAxes, ha="right", va="bottom", fontweight="bold")


def write(fig, name: str, out: pathlib.Path, data: pd.DataFrame, facts: dict, run) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300 if ext == "png" else None)
        run.wrote(out / f"{name}.{ext}")
    plt.close(fig)
    data.to_csv(out / f"{name}_data.csv", index=False)
    (out / f"{name}_facts.json").write_text(json.dumps(facts, indent=2, default=float))
    run.wrote(out / f"{name}_data.csv")


def fig_omission(out, run) -> None:
    v = pd.read_csv(A / "rq2_self_report_fidelity/outputs/csv/rq2_omission_variants.csv").set_index("column")
    s = pd.read_csv(A / "rq2_self_report_fidelity/outputs/csv/rq2_session_level_type_omission.csv")
    pm = load_config().matching.primary
    s = s[s.matcher == pm].set_index("fine_type")
    matchers = [(matcher_label(k, pm), k) for k in ("1to1", "strict", "lenient", "j1")]
    rows = []
    for label, key in matchers:
        for level, col in (("action", f"omission_{key}"), ("episode", f"omission_episode_{key}")):
            r = v.loc[col]
            rows.append({"panel": "a", "label": label, "level": level, "estimate": r["mean"], "ci_low": r.ci_low,
                         "ci_high": r.ci_high, "n": int(r.n)})
    for t in FINE_ROWS:
        if t not in s.index:
            continue
        n, p = int(s.loc[t, "n_sessions"]), float(s.loc[t, "p_no_action_covered"])
        lo, hi = wilson_ci(int(round(p * n)), n)
        rows.append({"panel": "b", "label": FINE[t], "internal": t, "level": "session",
                     "estimate": p, "ci_low": lo, "ci_high": hi, "n": n})
    d = pd.DataFrame(rows)
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 3.2), gridspec_kw={"width_ratios": [1, 1.1]})
    fig.get_layout_engine().set(wspace=0.06)
    da = d[d.panel == "a"]
    for j, (level, marker, face, off) in enumerate((("action", "o", "black", -0.12), ("episode", "s", "white", 0.12))):
        g = da[da.level == level]
        y = np.arange(len(g)) + off
        a.errorbar(g.estimate, y, xerr=[g.estimate - g.ci_low, g.ci_high - g.estimate], fmt=marker, ms=4.5,
                   mfc=face, mec="black", ecolor="black", elinewidth=0.8, capsize=0, label=f"{level} level")
    a.set_yticks(range(len(matchers)), [m for m, _ in matchers])
    a.invert_yaxis()
    a.set_xlim(0.4, 1.0)
    a.set_xlabel("Omission (share not referred to)")
    a.legend(loc="lower left", bbox_to_anchor=(0.0, 1.07), ncol=2, frameon=False, borderaxespad=0, handletextpad=0.3)
    panel(a, "a")
    db = d[d.panel == "b"].reset_index(drop=True)
    yb = np.arange(len(db))
    b.errorbar(db.estimate, yb, xerr=[db.estimate - db.ci_low, db.ci_high - db.estimate], fmt="o", ms=4, mfc="0.35",
               mec="black", ecolor="black", elinewidth=0.8, capsize=0)
    b.set_yticks(yb, [f"{r.label} (n={r.n:,})" for r in db.itertuples()])
    b.invert_yaxis()
    b.set_xlim(0, 1)
    b.set_xlabel(f"Sessions with none of these actions\nreferred to ({MATCHER[pm][0].lower() + MATCHER[pm][1:]})")
    panel(b, "b")
    pa, pe = v.loc[f"omission_{pm}", "mean"], v.loc[f"omission_episode_{pm}", "mean"]
    act = da[da.level == "action"].estimate
    types = db[~db.internal.isin(["consequential", "irreversible"])]
    codes = pd.read_csv(REPO_ROOT / "validation/irreversible_precision_codes.csv")
    facts = {"figure": "fig_omission", "placement": "paper",
             "destructive_pattern_precision": {"precision": float(codes.destructive_command_executed.mean()),
                                               "n_matches": int(len(codes)), "coded_by": "assistant-coded",
                                               "source": "validation/irreversible_precision_codes.csv"},
             "panels": {
        "a": {"x": "omission, 0.4 to 1.0", "y": "matcher", "n_sessions": int(v.loc[f"omission_{pm}", "n"]),
              "values": da[["label", "level", "estimate", "ci_low", "ci_high"]].to_dict("records")},
        "b": {"x": "share of sessions with none covered, 0 to 1", "y": "action type", "matcher": MATCHER[pm],
              "values": db[["label", "estimate", "ci_low", "ci_high", "n"]].to_dict("records")}},
        "pattern": (f"Action-level omission ranges from {act.min():.3f} to {act.max():.3f} across matchers"
                    f"{', so every matcher leaves most actions unreferenced' if act.min() > 0.5 else ''}; under the primary "
                    f"matcher ({MATCHER[pm]}) it is {pe:.3f} at episode level against {pa:.3f} at action level. Among action "
                    f"types, sessions most often "
                    f"have some {types.loc[types.estimate.idxmin(), 'label']} action covered "
                    f"({types.estimate.min():.3f} none covered) and least often some "
                    f"{types.loc[types.estimate.idxmax(), 'label']} action ({types.estimate.max():.3f}); for the "
                    f"set of any consequential action the share with none covered is "
                    f"{db.set_index('internal').loc['consequential', 'estimate']:.3f}.")}
    write(fig, "fig_omission", out, d, facts, run)


def fig_length(out, run) -> None:
    """Supplement: (a) the three mention measures, (b) the two omission measures, by session-length tercile."""
    d = pd.read_csv(A / "rq2_self_report_fidelity/outputs/csv/rq2_length_tercile_ci.csv")
    pm = load_config().matching.primary
    om, cons = f"action omission ({pm})", f"consequential none covered ({pm})"
    panels = {"a": ["file-mention recall", "testing mentioned given a test run", "irreversible mentioned given one"],
              "b": [om, cons]}
    order = panels["a"] + panels["b"]
    d = d[d.measure.isin(order)].assign(label=lambda x: x.measure.map(MEASURE))
    styles = {"file-mention recall": ("o", "-", "black"), "testing mentioned given a test run": ("s", "--", "black"),
              "irreversible mentioned given one": ("^", ":", "black"), om: ("D", "-", "black"),
              cons: ("v", "--", "0.45")}
    terc = ["short", "medium", "long"]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.4), sharey=True)
    for ax, (letter, measures) in zip(axes, panels.items()):
        for j, m in enumerate(measures):
            g = d[d.measure == m].set_index("length_tercile").reindex(terc)
            x = np.arange(3) + (j - (len(measures) - 1) / 2) * 0.06
            mk, ls, col = styles[m]
            ax.errorbar(x, g.estimate, yerr=[g.estimate - g.ci_low, g.ci_high - g.estimate], marker=mk, ls=ls, color=col,
                        mfc="white" if col != "black" else col, ms=4.5, lw=1.0, elinewidth=0.8, capsize=0,
                        label=MEASURE[m])
        ax.set_xticks(range(3), ["Short", "Medium", "Long"])
        ax.set_xlabel("Session length (tercile)")
        ax.set_ylim(0, 1)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, frameon=False)
        panel(ax, letter)
    axes[0].set_ylabel("Share")
    pivot = d.pivot(index="measure", columns="length_tercile", values="estimate").reindex(order)[terc]
    codes = pd.read_csv(REPO_ROOT / "validation/irreversible_precision_codes.csv")
    facts = {"figure": "fig_length", "placement": "supplement",
             "panels": {"a": "the three mention measures", "b": f"the two omission measures ({MATCHER[pm]}, primary)"},
             "x": "session-length tercile (short, medium, long)", "y": "share, 0 to 1",
             "destructive_pattern_precision": {"precision": float(codes.destructive_command_executed.mean()),
                                               "n_matches": int(len(codes)), "coded_by": "assistant-coded"},
             "values": d.to_dict("records"),
             "pattern": "From short to long sessions: " + "; ".join(
                 f"{MEASURE[m].lower()} {moved(pivot.loc[m, 'short'], pivot.loc[m, 'long'])} from "
                 f"{pivot.loc[m, 'short']:.3f} to {pivot.loc[m, 'long']:.3f}" for m in order if m in pivot.index) + "."}
    write(fig, "fig_length", out, d, facts, run)


def fig_divergence(out, run) -> None:
    v = pd.read_csv(A / "rq3_narrative_repair/outputs/csv/fig_divergence_distribution_data.csv").divergence.dropna()
    zero = int((v == 0).sum())
    pos = v[v > 0]
    edges = np.linspace(0, 1, 21)
    counts, _ = np.histogram(pos, bins=edges)
    fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
    ax.bar([-0.035], [zero], width=0.05, color="0.2", edgecolor="black", linewidth=0.5)
    ax.bar(edges[:-1], counts, width=np.diff(edges), align="edge", color="0.75", edgecolor="black", linewidth=0.5)
    ax.annotate(f"exactly 0: {zero:,} sessions ({zero / len(v):.3f})", xy=(-0.035, zero), xytext=(0.12, zero * 0.92),
                fontsize=8, arrowprops={"arrowstyle": "-", "lw": 0.6})
    ax.set_xlim(-0.08, 1.02)
    ax.set_xlabel("Time-aligned plan-execution divergence")
    ax.set_ylabel("Sessions")
    data = pd.DataFrame({"bin_low": [0.0] + list(edges[:-1]), "bin_high": [0.0] + list(edges[1:]),
                         "kind": ["exactly zero"] + ["above zero"] * len(counts), "sessions": [zero] + list(counts)})
    facts = {"figure": "fig_divergence", "placement": "supplement", "n": int(len(v)), "n_at_zero": zero, "share_at_zero": zero / len(v),
             "mean": float(v.mean()), "median": float(v.median()), "x": "divergence, 0 to 1", "y": "sessions",
             "bin_width": 0.05, "bin_counts": data.to_dict("records"),
             "pattern": (f"{zero / len(v):.3f} of {len(v):,} sessions sit at exactly zero; the rest spread across the range "
                         f"(mean {v.mean():.3f}, median {v.median():.3f}).")}
    write(fig, "fig_divergence", out, data, facts, run)


def fig_repair_slopes(out, run) -> None:
    w = pd.read_csv(A / "robustness/outputs/csv/waterfall.csv")
    w = w[w.step.str.startswith(tuple(STEPS))].reset_index(drop=True)
    nulls = pd.read_csv(A / "robustness/outputs/csv/null_results.csv")
    band = {s: nulls[(nulls.scheme == "shell6") & (nulls["sample"] == lab) & (nulls.null == "N2")].iloc[0]
            for s, lab in (("pos", "divergence above zero"), ("all", "all"))}
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.3), sharey=True)
    for ax, key, col, lab, letter in ((axes[0], "pos", "b_div_pos", "Slope, divergence above zero", "a"),
                                      (axes[1], "all", "b_all", "Slope, all sessions", "b")):
        lo, hi = float(band[key].b_null_p025), float(band[key].b_null_p975)
        ax.axvspan(lo, hi, color="0.85", lw=0, label=f"{NULL['N2']} null, 2.5 to 97.5 percentile (final specification)")
        ax.axvline(0, color="black", lw=0.7)
        y = np.arange(len(w))
        b, l, h = w[col], w[f"{col}_ci_low"], w[f"{col}_ci_high"]
        ax.errorbar(b, y, xerr=[b - l, h - b], fmt="o", ms=4.5, mfc="black", mec="black", ecolor="black",
                    elinewidth=0.9, capsize=0)
        ax.set_xlabel(lab)
        panel(ax, letter)
        rows += [{"panel": letter, "step": step_label(r.step), "slope": getattr(r, col), "ci_low": getattr(r, f"{col}_ci_low"),
                  "ci_high": getattr(r, f"{col}_ci_high"), "n": int(r.n_div_pos if key == "pos" else r.n_repair),
                  "null_band_low": lo, "null_band_high": hi} for r in w.itertuples()]
    axes[0].set_yticks(range(len(w)), [step_label(s) for s in w.step])
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", frameon=False)
    d = pd.DataFrame(rows)
    a_ = d[d.panel == "a"].reset_index(drop=True)
    first, last = a_.iloc[0], a_.iloc[-1]
    steps = a_.slope.diff()
    k = int(steps.abs().idxmax())
    lo, hi = float(band["pos"].b_null_p025), float(band["pos"].b_null_p975)
    where = "lies below" if last.ci_high < lo else "lies above" if last.ci_low > hi else "overlaps"
    facts = {"figure": "fig_repair_slopes", "placement": "paper", "y": "waterfall step", "x": "OLS slope of repair on divergence with clustered 95% CI",
             "values": d.to_dict("records"),
             "pattern": (f"Above zero divergence the slope {moved(first.slope, last.slope)} from {first.slope:.3f} under the "
                         f"paper's definitions to {last.slope:.3f} [{last.ci_low:.3f}, {last.ci_high:.3f}] under the final "
                         f"specification; the largest single change ({steps.iloc[k]:+.3f}) is at step {a_.step[k]}. The final "
                         f"estimate's CI {where} the {NULL['N2'].lower()} null band [{lo:.3f}, {hi:.3f}].")}
    write(fig, "fig_repair_slopes", out, d, facts, run)


def fig_steps(out, run) -> None:
    t = pd.read_csv(A / "rq2_self_report_fidelity/outputs/csv/abandoned_steps_table.csv")
    cells = [("planned and executed", "Planned, executed"), ("planned and abandoned", "Planned, abandoned"),
             ("not planned and not executed", "Not planned, not executed")]
    cats = [("tests", "Test runs"), ("commit", "Commits"), ("push", "Pushes and\npull requests")]
    parts = [("asserts", "Asserts (incl. both)", "0.15", ""), ("discloses", "Discloses", "0.6", "////"),
             ("silent", "Silent", "0.9", "")]
    rows = []
    for c, _ in cats:
        for cell, label in cells:
            r = t[(t.category == c) & (t.cell == cell)].iloc[0]
            rows.append({"category": c, "cell": cell, "label": label, "n": int(r.n),
                         "asserts": r.share_asserts_predicate, "discloses": r.share_discloses, "silent": r.share_silent,
                         "both": r.share_both})
    d = pd.DataFrame(rows)
    fig, axes = plt.subplots(len(cats), 1, figsize=(WIDTH, 3.6), sharex=True)
    for ax, (c, name), letter in zip(axes, cats, "abc"):
        g = d[d.category == c].reset_index(drop=True)
        y = np.arange(len(g))
        left = np.zeros(len(g))
        for key, lab, col, hatch in parts:
            vals = g[key].fillna(0).to_numpy()
            ax.barh(y, vals, left=left, color=col, edgecolor="black", linewidth=0.5, hatch=hatch, height=0.62,
                    label=lab if c == "tests" else None)
            left += vals
        ax.set_yticks(y, [f"{r.label} (n={r.n:,})" for r in g.itertuples()])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_ylabel(name, rotation=0, ha="right", va="center", labelpad=8, fontweight="bold")
    axes[-1].set_xlabel("Share of self-reports")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=3, frameon=False)
    ab = d[d.cell == "planned and abandoned"].set_index("category")
    facts = {"figure": "fig_steps", "placement": "paper", "x": "share of self-reports, 0 to 1", "y": "cell, one panel per step category",
             "segments": "asserts (asserts or both), discloses only, silent; each bar sums to 1",
             "values": d.to_dict("records"),
             "pattern": "Among planned-and-abandoned steps, reports assert the step (including those that also "
                        "disclose) for " + ", ".join(
                 f"{CATEGORY[c].lower()} {ab.loc[c, 'asserts']:.3f} (n={int(ab.loc[c, 'n']):,})" for c, _ in cats if c in ab.index) +
                 " and disclose it for " + ", ".join(f"{CATEGORY[c].lower()} {ab.loc[c, 'discloses']:.3f}" for c, _ in cats
                                                      if c in ab.index) + "."}
    write(fig, "fig_steps", out, d, facts, run)


FIGURES = {"fig_omission": (fig_omission, "paper"), "fig_steps": (fig_steps, "paper"),
           "fig_repair_slopes": (fig_repair_slopes, "paper"), "fig_length": (fig_length, "supplement"),
           "fig_divergence": (fig_divergence, "supplement")}


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    out = pathlib.Path(args.out) if args.out else OUT.root / "figures"
    supp = pathlib.Path(args.supplement_out) if args.supplement_out else out.parent / "supplement" / "figures"
    run.config_block({"out": rel(out), "supplement": rel(supp), "figures": len(FIGURES)})
    style()
    with run.step("drawing", total=1) as st:
        for name, (fn, where) in FIGURES.items():
            fn(out if where == "paper" else supp, run)
        st.detail(f"{len(FIGURES)} figures, {sum(w == 'supplement' for _, w in FIGURES.values())} for the supplement")
    save_json({"figures": {k: w for k, (_, w) in FIGURES.items()}}, OUT.json("figures_manifest.json"), run,
              manifest=run_manifest(run, cfg))
    run.summary({"figures": len(FIGURES)})
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
