#!/usr/bin/env python
"""Results by scaffold and model family, and the pre-specified equivalence tests."""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import load_config                                  # noqa: E402
from src.io_utils import run_manifest, save_csv, save_json, save_txt  # noqa: E402
from src.logging_utils import fmt_int, start_run                    # noqa: E402
from src.measures import fit_block                                  # noqa: E402
from src.paths import DATA_INTERIM, DATA_PROCESSED, Outputs, rel    # noqa: E402
from src.plotting import save_bundle, scaffold_panels, style        # noqa: E402
from src.stats_utils import SESOI_LN_OR, equivalence, logit_clustered, ols_clustered  # noqa: E402

OUT = Outputs(__file__)
MIN_N = 100
CLAUDE_CODE = "Claude Code"
OUTCOME = "later_human_edit"
TAG = {"j1": "J1", "strict": "strict", "lenient": "lenient"}
PANEL = {"j1": "Omission, model matcher", "strict": "Omission, strict bound", "lenient": "Omission, lenient bound"}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sessions", default=str(DATA_PROCESSED / "sessions_v2.csv"))
    ap.add_argument("--seed", type=int, default=None)
    return ap.parse_args()


def family(model) -> str | None:
    if not isinstance(model, str) or not model:
        return None
    m = re.match(r"[a-zA-Z]+(?:-[a-zA-Z]+)*", model)
    return m.group(0).lower() if m else None


def stratum(d: pd.DataFrame, name: str) -> dict:
    om = d[d.omission_1to1.notna()]
    rep = d[d.repair.notna() & d.divergence.notna()]
    pos = rep[rep.divergence > 0]
    slope = fit_block(pos)
    div = d[d.divergence.notna()]
    return {"scaffold": name, "n": len(d), "n_omission": len(om), "omission_1to1": om.omission_1to1.mean(),
            "omission_strict": om.omission_strict.mean(), "omission_lenient": om.omission_lenient.mean(),
            "omission_j1": om.omission_j1.mean() if "omission_j1" in om else np.nan,
            "omission_episode_strict": om.omission_episode_strict.mean(),
            "oversight_recall": d.oversight_recall.mean() if "oversight_recall" in d else np.nan,
            "n_recoverability": int(d.reconstruction_f1.notna().sum()) if "reconstruction_f1" in d else 0,
            "recoverability": d.reconstruction_f1.mean() if "reconstruction_f1" in d else np.nan,
            "n_divergence": len(div), "divergence": div.divergence.mean(),
            "divergence_share_zero": float((div.divergence == 0).mean()) if len(div) else np.nan,
            "n_repair_div_pos": slope["n"], "repair_slope": slope["b"], "repair_slope_ci_low": slope["ci_low"],
            "repair_slope_ci_high": slope["ci_high"], "repair_rho": slope["rho"]}


def _z(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std()


def std_ols(d: pd.DataFrame, y: str, x: str, covs: list[str], label: str) -> dict:
    cols = [y, x, "repo_id"] + covs
    f = d.dropna(subset=cols).copy()
    for c in [y, x] + covs:
        f[c] = _z(pd.to_numeric(f[c], errors="coerce"))
    fit = ols_clustered(f"{y} ~ {x}" + "".join(f" + {c}" for c in covs), f, "repo_id", label)
    t = fit.term(x)
    return {"contrast": label, "family": "OLS standardised", "n": fit.n,
            **equivalence(float(t["b"]), float(t["se"]), 0.10)}


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    sp = pathlib.Path(args.sessions)
    run.config_block({"sessions": rel(sp), "minimum stratum": MIN_N})
    if not sp.exists():
        run.fail(f"{rel(sp)} not found", "python data_processing/04_build_analysis_dataset.py")

    with run.step("loading", total=5) as st:
        d = pd.read_csv(sp, low_memory=False)
        for extra in ("j1_sessions", "j2_answers"):
            ep = DATA_PROCESSED / f"{extra}.parquet"
            if ep.exists():
                e = pd.read_parquet(ep)
                d = d.merge(e[[c for c in e if c == "session_id" or c.startswith(("omission", "oversight"))]],
                            on="session_id", how="left")
        d["is_claude_code"] = (d.agent == CLAUDE_CODE).astype(int)
        d["family"] = d.model.map(family) if "model" in d else None
        st.detail(f"{fmt_int(len(d))} sessions")

    with run.step("scaffold strata") as st:
        rows = [stratum(g, str(a)) for a, g in d.groupby("agent") if len(g[g.omission_1to1.notna()]) >= MIN_N]
        rest = d[d.agent != CLAUDE_CODE]
        if len(rest):
            rows.append(stratum(rest, "all except Claude Code"))
        scaffold = pd.DataFrame(rows)
        fam_rows = [stratum(g, str(k)) for k, g in d.groupby("family") if k and len(g[g.omission_1to1.notna()]) >= MIN_N]
        families = pd.DataFrame(fam_rows)
        st.detail(f"{len(scaffold)} scaffolds, {len(families)} model families")

    primary, order = cfg.matching.primary, (cfg.matching.primary, *cfg.matching.others)
    with run.step("interaction models") as st:
        inter, fits = {}, []
        r = d.dropna(subset=["repair", "divergence", "repo_id"])
        pos = r[r.divergence > 0]
        if len(pos) > 30 and pos.is_claude_code.nunique() > 1:
            f = ols_clustered("repair ~ divergence * is_claude_code", pos, "repo_id", "repair x scaffold")
            fits.append(f)
            inter["repair_divergence_x_claude_code"] = f.term("divergence:is_claude_code")
        for m in order:
            y, key = f"omission_{m}", f"omission_{m}_claude_code"
            if y not in d:
                continue
            o = d.dropna(subset=[y, "repo_id", "n_actions", "n_claims"])
            if len(o) > 30 and o.is_claude_code.nunique() > 1:
                f = ols_clustered(f"{y} ~ is_claude_code + n_actions + n_claims", o, "repo_id", f"{y} ~ scaffold")
                fits.append(f)
                inter[key] = {**f.term("is_claude_code"), "n": f.n,
                              "role": "primary" if m == primary else "sensitivity"}
        st.detail(f"{len(fits)} models")

    plan_sources = {}
    with run.step("structured plans by scaffold") as st:
        p = DATA_INTERIM / "plan_units_v2.parquet"
        if p.exists():
            plans = pd.read_parquet(p)
            agent = d.set_index("session_id").agent
            s = plans[plans.source == "structured"].session_id.drop_duplicates()
            plan_sources = {str(k): int(v) for k, v in s.map(agent).value_counts().items()}
        st.detail(f"{len(plan_sources)} scaffolds use structured plans")

    tests = []
    with run.step("equivalence tests") as st:
        covs = [c for c in ("turn_count", "n_actions_total", "n_claims") if c in d]
        v = d.dropna(subset=["divergence", OUTCOME, "repo_id"]).copy()
        if len(v) > 30 and v[OUTCOME].nunique() > 1:
            v["divergence_z"] = _z(v.divergence)
            fit = logit_clustered(f"{OUTCOME} ~ divergence_z", v, "repo_id", "divergence to edit")
            t = fit.term("divergence_z")
            tests.append({"contrast": "divergence -> later_human_edit", "family": "logistic, per SD", "n": fit.n,
                          **equivalence(float(t["b"]), float(t["se"]), SESOI_LN_OR, "log")})
        for y, label in (("omission_1to1", "omission (one-to-one) ~ later_human_edit"),
                         ("omission_strict", "omission (strict) ~ later_human_edit"),
                         ("omission_lenient", "omission (lenient) ~ later_human_edit"),
                         ("omission_j1", "omission (J1) ~ later_human_edit"),
                         ("reconstruction_f1", "recoverability ~ later_human_edit"),
                         ("oversight_recall", "oversight recall (J2) ~ later_human_edit")):
            if y in d and d[y].notna().sum() > 30 and d[OUTCOME].nunique() > 1:
                tests.append(std_ols(d, y, OUTCOME, [c for c in covs if d[c].notna().any()], label))
        if "reconstruction_f1" in d:
            c = d[["reconstruction_f1", "divergence"]].dropna()
            if len(c) > 30:
                rv = float(c.corr().iloc[0, 1])
                tests.append({"contrast": "recoverability ~ divergence", "family": "correlation", "n": len(c),
                              **equivalence(float(np.arctanh(rv)), float(1 / np.sqrt(len(c) - 3)),
                                            float(np.arctanh(0.10)), "fisher")})
        scaffold_rows = [(f"omission_{m}", f"scaffold: omission ({TAG[m]}, {'primary' if m == primary else 'sensitivity'})")
                         for m in order]
        for y, label in (*scaffold_rows,
                         ("reconstruction_f1", "scaffold: recoverability"),
                         ("divergence", "scaffold: divergence"), ("repair", "scaffold: repair")):
            if y in d and d[y].notna().sum() > 30 and d.is_claude_code.nunique() > 1:
                tests.append(std_ols(d, y, "is_claude_code", [], label))
        st.detail(f"{len(tests)} tests")

    with run.step("writing outputs") as st:
        style(cfg)
        fig, data, facts = scaffold_panels(scaffold, [(f"omission_{primary}", f"{PANEL[primary]} (primary)"),
                                                      ("recoverability", "Recoverability F1"),
                                                      ("divergence", "Divergence, time-aligned"),
                                                      ("repair_slope", "Repair slope, divergence above zero")], cfg)
        save_bundle(fig, "fig_measures_by_scaffold", OUT, cfg, run, data, facts)
        save_csv(scaffold, OUT.csv("scaffold_strata.csv"), run)
        save_csv(families, OUT.csv("model_family_strata.csv"), run)
        save_csv(pd.DataFrame(tests), OUT.csv("equivalence_tests.csv"), run)
        save_json({"scaffolds": scaffold.to_dict("records"), "families": families.to_dict("records"),
                   "interactions": inter, "structured_plans_by_scaffold": plan_sources, "equivalence": tests,
                   "primary_matcher": primary},
                  OUT.json("scaffold_and_equivalence.json"), run, manifest=run_manifest(run, cfg, inputs=[sp]))
        L = ["=" * 78, "  SCAFFOLD STRATA AND EQUIVALENCE TESTS", "=" * 78, ""]
        L += [f"  {t['contrast']:<44} n={t['n']:>6,} est={t['estimate']:+.3f} "
              f"90% CI [{t['ci90'][0]:+.3f}, {t['ci90'][1]:+.3f}]  {t['label']}" for t in tests]
        save_txt("\n".join(L), OUT.txt("scaffold_and_equivalence_report.txt"), run)
        st.detail("csv + json + txt + figure")

    run.summary({"scaffolds": len(scaffold), "model families": len(families), "equivalence tests": len(tests)})
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
