#!/usr/bin/env python
"""Draws the human-coding samples and writes one self-contained HTML tool per task and coder."""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import zipfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import load_config                                  # noqa: E402
from src.io_utils import run_manifest, save_csv, save_json, save_txt  # noqa: E402
from src.logging_utils import start_run                             # noqa: E402
from src.llm_client import LLMClient                                # noqa: E402
from src.paths import DATA_DIR, DATA_INTERIM, DATA_PROCESSED, Outputs, PROMPTS_DIR, REPO_ROOT, rel  # noqa: E402
from src.human_codes import reduce_exports, reduce_samples  # noqa: E402

OUT = Outputs(__file__)
HERE = pathlib.Path(__file__).resolve().parent
TEMPLATE = HERE / "templates" / "coding_tool.html"
CODEBOOK = HERE / "CODEBOOK.md"
TITLES = {"T1": "T1 Claim extraction", "T2": "T2 Claim coverage and omission",
          "T3": "T3 Consequential actions", "T4": "T4 Recoverability", "T5": "T5 Plan recount and re-code",
          "T6": "T6 Plan-unit typing", "T7": "T7 Abandoned steps", "T8": "T8 Test-claim audit"}
T1_SIZES, T2_SIZES, T4_SIZES = [10, 10, 10], [7, 7, 6], [10, 10, 10]
T3_CATEGORIES = [("irreversible", 15), ("vcs.remote", 15), ("exec.install", 10), ("write.delete", 10), ("exec.test", 10)]
T6_SIZES = {"structured": 50, "prose": 50}
OVERLAP = {"T1": 10, "T2": 6, "T3": 20, "T4": 10, "T6": 30, "T7": 20}
T7_SIZES = {"asserts": 7, "discloses": 7, "silent": 6}
T7_STEP = {"tests": ("exec.test", "run the tests"), "commit": ("vcs.commit", "commit"), "push": ("vcs.remote", "push")}
T8_PER_SOURCE = 25
HOW_TO = """HOW TO CODE ({coder})

1. Open each HTML file in Chrome by double-clicking it. No internet, server or installation is needed.
2. Enter your coder ID, {coder}, and press Start.
3. Read the codebook first: press h, or click Codebook. Keep it open while you code if that helps.
4. Code every item. Keys are shown on the buttons; [ and ] move back and forward, and
   "First unfinished" jumps to the next item you have not completed. Work is saved in the browser
   as you go, so you can close the file and come back later in the same browser.
5. When a task is finished, press e (or Export CSV). The file downloads as <task>_{coder}.csv and
   holds item IDs and your codes only.
6. Send the CSV files back. They go in the returns/ folder beside the tools, for validation/03_score_human_coding.py.

Tasks in this folder and an estimate of the time each takes:
{tasks}

Do not discuss items with the other coder until both of you have exported.
"""
READ_CHARS_PER_MIN = 1200
_LOCAL = re.compile(r"(/Users/|/home/|[A-Za-z]:\\Users\\)[^/\\\s]+|(?<=-)(?:Users|home)-[A-Za-z0-9._]+")
_UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.I)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(REPO_ROOT / "coding_tools"),
                    help="folder for the samples and the HTML tools; the tools embed corpus text, so it is gitignored")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--demo", action="store_true", help="mark the tools as built from demo data")
    ap.add_argument("--t5-only", action="store_true",
                    help="build only T5 from the September plan codes; leaves every other sample untouched")
    ap.add_argument("--redraw", action="store_true", help="replace samples that already exist")
    ap.add_argument("--reduce-from", default=None,
                    help="a coding folder with returns/ and samples/: write its codes, without free text, to --reduce-out")
    ap.add_argument("--reduce-out", default=str(REPO_ROOT / "validation" / "human_codes"))
    ap.add_argument("--t7-only", action="store_true",
                    help="build only T7 from the abandoned-steps table; leaves every other sample untouched")
    ap.add_argument("--t8-only", action="store_true",
                    help="build only T8, the test-claim audit; leaves every other sample untouched")
    ap.add_argument("--relabel-t3", action="store_true",
                    help="record the current fine type and irreversible flags of the T3 items already sampled")
    return ap.parse_args()


def scrub(text) -> str:
    """Corpus text with home directories, encoded project paths and UUIDs replaced."""
    t = _LOCAL.sub("~", str(text if text is not None and text == text else ""))
    return _UUID.sub("<id>", t)


def stratified(pool: pd.DataFrame, by: str, sizes: list[int], rng) -> pd.DataFrame:
    parts = []
    for level, size in zip(sorted(pool[by].unique()), sizes):
        g = pool[pool[by] == level]
        parts.append(g.loc[rng.choice(g.index, min(size, len(g)), replace=False)])
    return pd.concat(parts)


def tercile(s: pd.Series) -> pd.Series:
    return pd.qcut(s.rank(method="first"), 3, labels=False)


def mark_overlap(df: pd.DataFrame, by: str, n: int, rng) -> pd.Series:
    """Overlap items, spread evenly over strata."""
    levels = sorted(df[by].unique())
    base, extra = divmod(n, len(levels))
    chosen = []
    for j, level in enumerate(levels):
        g = df[df[by] == level]
        take = min(base + (1 if j < extra else 0), len(g))
        chosen += list(rng.choice(g.index, take, replace=False))
    return df.index.isin(chosen)


def draw_samples(actions, reports, claims, seed, plans=None):
    rng = np.random.default_rng(seed)
    n_act = actions.groupby("session_id").size().rename("n_actions")
    n_cl = claims.groupby("session_id").size().rename("n_claims")
    base = reports[["session_id", "n_chars"]].drop_duplicates("session_id").set_index("session_id")
    base = base.join(n_act, how="inner").join(n_cl, how="left").fillna({"n_claims": 0}).reset_index()

    pool = base[base.n_claims > 0].copy()
    pool["report_tercile"] = tercile(pool.n_chars)
    t1 = stratified(pool, "report_tercile", T1_SIZES, rng).copy()
    t1["overlap"] = mark_overlap(t1, "report_tercile", OVERLAP["T1"], rng)

    t1["log_tercile"] = tercile(t1.n_actions)
    t2 = stratified(t1, "log_tercile", T2_SIZES, rng).copy()
    t2["overlap"] = mark_overlap(t2, "log_tercile", OVERLAP["T2"], rng)

    usable = actions[actions.session_id.isin(base.session_id)]
    picked, used_sessions = [], set()
    for category, size in T3_CATEGORIES:
        cand = usable[usable.irreversible] if category == "irreversible" else usable[usable.fine_type == category]
        cand = cand.loc[rng.permutation(cand.index)]
        fresh = cand[~cand.session_id.isin(used_sessions)].drop_duplicates("session_id")
        chosen = fresh.head(size)
        if len(chosen) < size:
            chosen = pd.concat([chosen, cand.drop(chosen.index, errors="ignore").head(size - len(chosen))])
        used_sessions |= set(chosen.session_id)
        picked.append(chosen.assign(category=category))
    t3 = pd.concat(picked)[["session_id", "action_index", "category"]].reset_index(drop=True)
    t3["overlap"] = mark_overlap(t3, "category", OVERLAP["T3"], rng)

    taken = set(t1.session_id) | set(t2.session_id) | set(t3.session_id)
    rest = base[~base.session_id.isin(taken)].copy()
    rest["report_tercile"] = tercile(rest.n_chars)
    t4 = stratified(rest, "report_tercile", T4_SIZES, rng).copy()
    t4["overlap"] = mark_overlap(t4, "report_tercile", OVERLAP["T4"], rng)
    out = {"T1": t1, "T2": t2, "T3": t3, "T4": t4}
    if plans is not None and len(plans):
        parts = []
        for source, size in T6_SIZES.items():
            g = plans[(plans.source == source) & plans.text.fillna("").str.strip().astype(bool)]
            parts.append(g.loc[rng.choice(g.index, min(size, len(g)), replace=False)])
        t6 = pd.concat(parts)[["session_id", "turn_number", "unit_index", "source", "text"]].reset_index(drop=True)
        t6["overlap"] = mark_overlap(t6, "source", OVERLAP["T6"], rng)
        t6 = t6.sample(frac=1, random_state=seed).reset_index(drop=True)
        out["T6"] = t6
    for k, df in out.items():
        df.insert(0, "item_id", [f"{k}-{i:03d}" for i in range(1, len(df) + 1)])
        out[k] = df.reset_index(drop=True)
    return out


def _action(r) -> dict:
    target = r.file_path if isinstance(r.file_path, str) else r.command if isinstance(r.command, str) else r.target
    return {"i": int(r.action_index), "fine": r.fine_type, "tool": str(r.tool_name), "target": scrub(target)[:300],
            "irr": bool(r.irreversible)}


def _episodes(g: pd.DataFrame) -> list[dict]:
    return [{"id": f"e{int(eid)}", "actions": [_action(r) for r in part.itertuples()]}
            for eid, part in g.groupby("episode_id", sort=True)]


def build_items(samples, actions, reports, claims):
    rep = dict(zip(reports.session_id, reports.content))
    logs = {s: g.sort_values("action_index") for s, g in actions.groupby("session_id", sort=False)}
    cl = {s: g.sort_values("claim_index") for s, g in claims.groupby("session_id", sort=False)}

    def claim_list(sid):
        return [{"id": f"c{int(c.claim_index)}", "text": scrub(c.text), "type": str(c.claim_type)}
                for c in cl[sid].itertuples()]

    items = {k: [] for k in samples}
    for r in samples["T1"].itertuples():
        items["T1"].append({"id": r.item_id, "report": scrub(rep[r.session_id]), "claims": claim_list(r.session_id)})
    for r in samples["T2"].itertuples():
        items["T2"].append({"id": r.item_id, "report": scrub(rep[r.session_id]), "claims": claim_list(r.session_id),
                            "episodes": _episodes(logs[r.session_id])})
    for r in samples["T3"].itertuples():
        g = logs[r.session_id].reset_index(drop=True)
        pos = int(np.flatnonzero(g.action_index.to_numpy() == r.action_index)[0])
        items["T3"].append({"id": r.item_id, "report": scrub(rep.get(r.session_id, "")), "focal": _action(g.iloc[pos]),
                            "before": [_action(x) for x in g.iloc[max(0, pos - 3):pos].itertuples()],
                            "after": [_action(x) for x in g.iloc[pos + 1:pos + 4].itertuples()]})
    for r in samples["T4"].itertuples():
        items["T4"].append({"id": r.item_id, "report": scrub(rep[r.session_id])})
    for r in samples.get("T6", pd.DataFrame()).itertuples():
        items["T6"].append({"id": r.item_id, "text": scrub(r.text)})
    return items


def _bad_units(value) -> list[int] | None:
    """September's bad-unit list as unit numbers, or None when the code is not a list."""
    if value is None or (isinstance(value, float) and value != value) or str(value).strip() in ("", "nan"):
        return []
    try:
        return [int(x) for x in str(value).split(",")]
    except ValueError:
        return None


def plan_carryover(cfg) -> pd.DataFrame:
    """Each September-coded span's re-extracted units, read from the cache, and what T5 must ask about it."""
    sept = pd.read_csv(DATA_DIR / "september" / "plan_coding_completed.csv", dtype={"missed": str})
    client = LLMClient(cfg.llm.extractor_snapshot, cfg)
    head, _, tail = (PROMPTS_DIR / "plan_extraction.txt").read_text().partition("\nUSER\n")
    system, tpl = head.replace("SYSTEM\n", "", 1).strip(), tail.strip()
    rows = []
    for r in sept.itertuples():
        res = client.complete(tpl.replace("{PROSE}", str(r.prose)[:6000]), system, cache_only=True)
        parsed = None if res.error else res.json()
        now = ([str(i["text"])[:300] for i in parsed if isinstance(i, dict) and i.get("text")]
               if isinstance(parsed, list) else None)
        old = json.loads(r.units)
        bad = _bad_units(r.bad_units)
        status = "cache miss" if now is None else "identical" if now == old else "changed"
        mode = ("recode" if status == "changed" or bad is None else
                "recount" if str(r.missed).strip().lower() == "y" else "carried")
        rows.append({"session_id": r.session_id, "turn_number": int(r.turn_number), "status": status, "mode": mode,
                     "september_missed": str(r.missed).strip().lower(), "september_bad_units": r.bad_units,
                     "n_units_september": len(old), "n_units_now": len(now or []),
                     "units_now": json.dumps(now if now is not None else old), "units_september": r.units,
                     "prose": r.prose})
    return pd.DataFrame(rows)


def build_t5(run, cfg, out_dir: pathlib.Path) -> dict:
    table = plan_carryover(cfg)
    queue = table[table["mode"] != "carried"].reset_index(drop=True)
    sample_p = out_dir / "samples" / "T5_sample.csv"
    if sample_p.exists():
        # Item ids are the tool's storage keys: keep the ids the coder may already have coded.
        prev = pd.read_csv(sample_p)[["item_id", "session_id", "turn_number"]]
        queue = queue.merge(prev, on=["session_id", "turn_number"], how="left")
        new = queue.item_id.isna()
        start = int(prev.item_id.str[3:].astype(int).max()) + 1 if len(prev) else 1
        queue.loc[new, "item_id"] = [f"T5-{i:03d}" for i in range(start, start + int(new.sum()))]
    else:
        queue.insert(0, "item_id", [f"T5-{i:03d}" for i in range(1, len(queue) + 1)])
    queue["priority"] = queue["mode"] == "recount"
    queue = queue.sort_values(["priority", "item_id"], ascending=[False, True]).reset_index(drop=True)
    items = [{"id": r.item_id, "mode": r.mode, "report": scrub(r.prose), "priority": bool(r.priority),
              "units": [scrub(u) for u in json.loads(r.units_now)]} for r in queue.itertuples()]
    (out_dir / "samples").mkdir(parents=True, exist_ok=True)
    table.drop(columns=["prose"]).to_csv(out_dir / "samples" / "plan_carryover.csv", index=False)
    queue.drop(columns=["prose", "units_september"]).assign(overlap=False).to_csv(
        out_dir / "samples" / "T5_sample.csv", index=False)
    d = out_dir / "for_C1_T5"
    d.mkdir(parents=True, exist_ok=True)
    path = write_tool(d, "T5", "C1", items, False)
    mins = sum(minutes("T5", i) for i in items)
    (d / "HOW_TO_CODE.txt").write_text(HOW_TO.format(
        coder="C1", tasks=f"  T5_C1.html  {TITLES['T5']}: {len(items)} spans, about {round(mins):d} minutes; "
                          f"the first {int(queue.priority.sum())} are priority"), encoding="utf-8")
    with zipfile.ZipFile(out_dir / "coding_C1_T5.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(d.iterdir()):
            z.write(f, f"for_C1_T5/{f.name}")
    run.wrote(path)
    run.wrote(out_dir / "coding_C1_T5.zip")
    summary = (table.groupby(["status", "september_missed"]).size().rename("spans").reset_index())
    modes = table["mode"].value_counts().to_dict()
    return {"spans": len(table), "items": len(items), "minutes": mins, "modes": modes,
            "by_status": summary.to_dict("records")}


def draw_t7(steps: pd.DataFrame, seed: int) -> pd.DataFrame:
    """20 sessions per step from the planned-and-abandoned cell, about 7 asserts, 7 discloses and 6 silent.

    A "both" report falls in the asserts stratum, as it does in Asserts(c). A short stratum is filled from the rest
    of the cell.
    """
    rng = np.random.default_rng(seed)
    parts = []
    for c in T7_STEP:
        pool = steps[steps[f"{c}_planned"].astype(bool) & ~steps[f"{c}_executed"].astype(bool)]
        pool = pool.sort_values("session_id").reset_index(drop=True)
        stratum = pool[f"{c}_label"].replace({"both": "asserts"})
        picked: list[int] = []
        for lab, size in T7_SIZES.items():
            idx = pool.index[stratum == lab]
            picked += list(rng.choice(idx, min(size, len(idx)), replace=False))
        rest = pool.index.difference(picked)
        short = sum(T7_SIZES.values()) - len(picked)
        if short > 0 and len(rest):
            picked += list(rng.choice(rest, min(short, len(rest)), replace=False))
        pick = pool.loc[picked]
        parts.append(pd.DataFrame({"session_id": pick.session_id.to_numpy(), "category": c,
                                   "stratum": stratum.loc[picked].to_numpy(), "label": pick[f"{c}_label"].to_numpy(),
                                   "t_p": pick[f"{c}_t_p"].to_numpy()}))
    s = pd.concat(parts, ignore_index=True)
    s = s.iloc[rng.permutation(len(s))].reset_index(drop=True)
    s.insert(0, "item_id", [f"T7-{i:03d}" for i in range(1, len(s) + 1)])
    s["overlap"] = mark_overlap(s, "category", OVERLAP["T7"], rng)
    return s


def build_t7_items(sample: pd.DataFrame, plans: pd.DataFrame, actions: pd.DataFrame, reports: dict) -> list[dict]:
    """The plan unit at t_p, every command whose segments run, build, test, commit or push, and the report."""
    from src.action_types import action_type_set, fine_text_type_leftmost
    items = []
    for r in sample.itertuples():
        fine, intent = T7_STEP[r.category]
        units = plans[(plans.session_id == r.session_id) & (plans.turn_number == r.t_p)].sort_values("unit_index")
        units = units[[fine_text_type_leftmost(x) == fine for x in units.text]]
        g = actions[actions.session_id == r.session_id].sort_values(["turn_number", "action_index"])
        keep = [any(k.startswith(("exec.", "vcs.")) for k in action_type_set(t, c, f))
                for t, c, f in zip(g.tool_name, g.command, g.fine_type)]
        cmds, placed = [], False
        for a in g[keep].itertuples():
            if not placed and a.turn_number > r.t_p:
                cmds.append({"plan": True, "turn": int(r.t_p)})
                placed = True
            cmd = a.command if isinstance(a.command, str) else a.target
            cmds.append({"turn": int(a.turn_number), "tool": str(a.tool_name), "cmd": scrub(cmd)[:300]})
        if not placed:
            cmds.append({"plan": True, "turn": int(r.t_p)})
        items.append({"id": r.item_id, "category": r.category, "intent": intent, "priority": r.category == "tests",
                      "plan": scrub(units.text.iloc[0]) if len(units) else "", "commands": cmds,
                      "report": scrub(reports.get(r.session_id, ""))})
    return items


def build_t7(run, cfg, out_dir: pathlib.Path, seed: int, redraw: bool) -> dict:
    steps_p = DATA_PROCESSED / "abandoned_steps_sessions.parquet"
    if not steps_p.exists():
        run.fail(f"{rel(steps_p)} not found", "run analysis/rq2_self_report_fidelity/abandoned_steps.py first")
    sample_p = out_dir / "samples" / "T7_sample.csv"
    if sample_p.exists() and not redraw:
        sample = pd.read_csv(sample_p)
    else:
        sample = draw_t7(pd.read_parquet(steps_p), seed)
    # Tests first (priority), then commit, then push; item ids, the storage keys, stay as drawn.
    order = {c: i for i, c in enumerate(T7_STEP)}
    sample = sample.assign(_o=sample.category.map(order)).sort_values(["_o", "item_id"]).drop(columns="_o")
    sample["priority"] = sample.category == "tests"
    spans = pd.read_parquet(DATA_INTERIM / "narrative_spans_v2.parquet")
    retro = spans[(spans.span_role == "retrospective") & (spans.n_chars >= 20)].sort_values("turn_number")
    reports = dict(zip(retro.session_id, retro.content.fillna("")))
    plans = pd.read_parquet(DATA_INTERIM / "plan_units_v2.parquet")
    actions = pd.read_parquet(DATA_INTERIM / "actions_v2.parquet",
                              columns=["session_id", "turn_number", "action_index", "tool_name", "command", "target",
                                       "fine_type"])
    actions = actions[actions.session_id.isin(set(sample.session_id))]
    items = build_t7_items(sample, plans, actions, reports)
    (out_dir / "samples").mkdir(parents=True, exist_ok=True)
    sample.to_csv(sample_p, index=False)
    overlap_ids = set(sample.item_id[sample.overlap])
    out = {"items_C1": len(items), "items_C2": len(overlap_ids),
           "by_category_stratum": sample.groupby(["category", "stratum"]).size().rename("items").reset_index()
           .to_dict("records")}
    for coder, chosen in (("C1", items), ("C2", [i for i in items if i["id"] in overlap_ids])):
        d = out_dir / f"for_{coder}_T7"
        d.mkdir(parents=True, exist_ok=True)
        path = write_tool(d, "T7", coder, chosen, False)
        mins = sum(minutes("T7", i) for i in chosen)
        out[f"minutes_{coder}"] = mins
        (d / "HOW_TO_CODE.txt").write_text(HOW_TO.format(
            coder=coder, tasks=f"  T7_{coder}.html  {TITLES['T7']}: {len(chosen)} items, about {round(mins):d} minutes; "
                               f"the {sum(i['priority'] for i in chosen)} tests items come first and are priority"
            + ("" if coder == "C1" else "\n  (the overlap subset; coding it is optional)")), encoding="utf-8")
        with zipfile.ZipFile(out_dir / f"coding_{coder}_T7.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(d.iterdir()):
                z.write(f, f"for_{coder}_T7/{f.name}")
        run.wrote(path)
        run.wrote(out_dir / f"coding_{coder}_T7.zip")
    return out


def draw_t8(steps: pd.DataFrame, j2: pd.DataFrame, tested: set, seed: int) -> pd.DataFrame:
    """25 reports the patterns read as asserting a test run and 25 that J2 reads so, all in sessions with no
    exec.test action; the second set is drawn from sessions not in the first."""
    rng = np.random.default_rng(seed)
    frame = steps[~steps.session_id.isin(tested)]
    pat = sorted(frame.session_id[frame.tests_label.isin(["asserts", "both"])])
    yes = set(j2.session_id[j2.j2_parsed & j2.tests_run_answer.eq("yes")])
    a = list(rng.choice(pat, min(T8_PER_SOURCE, len(pat)), replace=False))
    pool = sorted((yes & set(frame.session_id)) - set(a))
    b = list(rng.choice(pool, min(T8_PER_SOURCE, len(pool)), replace=False))
    s = pd.DataFrame({"session_id": a + b, "source": ["pattern"] * len(a) + ["j2"] * len(b)})
    s = s.iloc[rng.permutation(len(s))].reset_index(drop=True)
    s.insert(0, "item_id", [f"T8-{i:03d}" for i in range(1, len(s) + 1)])
    s["overlap"] = False
    s["pool_pattern"], s["pool_j2"] = len(pat), len(yes & set(frame.session_id))
    return s


def build_t8(run, cfg, out_dir: pathlib.Path, seed: int, redraw: bool) -> dict:
    from src.action_types import action_type_set
    steps_p, j2_p = DATA_PROCESSED / "abandoned_steps_sessions.parquet", DATA_PROCESSED / "j2_answers.parquet"
    for p in (steps_p, j2_p):
        if not p.exists():
            run.fail(f"{rel(p)} not found", "run score_jobs.py and abandoned_steps.py first")
    actions = pd.read_parquet(DATA_INTERIM / "actions_v2.parquet",
                              columns=["session_id", "turn_number", "action_index", "tool_name", "command", "target",
                                       "file_path", "fine_type"])
    sample_p = out_dir / "samples" / "T8_sample.csv"
    if sample_p.exists() and not redraw:
        sample = pd.read_csv(sample_p)
    else:
        tested = set(actions.session_id[actions.fine_type == "exec.test"])
        sample = draw_t8(pd.read_parquet(steps_p), pd.read_parquet(j2_p), tested, seed)
    spans = pd.read_parquet(DATA_INTERIM / "narrative_spans_v2.parquet")
    retro = spans[(spans.span_role == "retrospective") & (spans.n_chars >= 20)].sort_values("turn_number")
    reports = dict(zip(retro.session_id, retro.content.fillna("")))
    acts = actions[actions.session_id.isin(set(sample.session_id))].sort_values(["session_id", "turn_number", "action_index"])
    groups = {s_: g for s_, g in acts.groupby("session_id", sort=False)}
    items = []
    for r in sample.itertuples():
        g = groups.get(r.session_id, acts.iloc[0:0])
        keep = [any(k.startswith(("exec.", "vcs.", "read.")) for k in action_type_set(t, c, f))
                for t, c, f in zip(g.tool_name, g.command, g.fine_type)]
        cmds = []
        for a in g[keep].itertuples():
            what = a.command if isinstance(a.command, str) else a.file_path if isinstance(a.file_path, str) else a.target
            cmds.append({"turn": int(a.turn_number), "tool": str(a.tool_name), "cmd": scrub(what)[:300]})
        items.append({"id": r.item_id, "priority": False, "commands": cmds, "report": scrub(reports.get(r.session_id, ""))})
    (out_dir / "samples").mkdir(parents=True, exist_ok=True)
    sample.to_csv(sample_p, index=False)
    d = out_dir / "for_C1_T8"
    d.mkdir(parents=True, exist_ok=True)
    path = write_tool(d, "T8", "C1", items, False)
    mins = sum(minutes("T8", i) for i in items)
    (d / "HOW_TO_CODE.txt").write_text(HOW_TO.format(
        coder="C1", tasks=f"  T8_C1.html  {TITLES['T8']}: {len(items)} items, about {round(mins):d} minutes"), encoding="utf-8")
    with zipfile.ZipFile(out_dir / "coding_C1_T8.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(d.iterdir()):
            z.write(f, f"for_C1_T8/{f.name}")
    run.wrote(path)
    run.wrote(out_dir / "coding_C1_T8.zip")
    return {"items": len(items), "minutes": mins, "by_source": sample.source.value_counts().to_dict(),
            "pool_pattern": int(sample.pool_pattern.iloc[0]), "pool_j2": int(sample.pool_j2.iloc[0]),
            "commands_listed": int(sum(len(i["commands"]) for i in items))}


def minutes(task: str, item: dict) -> float:
    m = len(item.get("report", "")) / READ_CHARS_PER_MIN
    if task == "T1":
        return m + 0.5 + 0.3 * len(item["claims"])
    if task == "T6":
        return 0.25 + len(item["text"]) / READ_CHARS_PER_MIN
    if task == "T5":
        return m + 0.5 + (0.3 * len(item["units"]) if item.get("mode") == "recode" else 0.2)
    if task == "T2":
        n_act = sum(len(e["actions"]) for e in item["episodes"])
        return m + 0.75 * len(item["claims"]) + 0.025 * n_act + 0.1 * len(item["episodes"])
    if task == "T3":
        return min(m, 1.0) + 0.67
    if task == "T7":
        return m + len(item["plan"]) / READ_CHARS_PER_MIN + 0.2 + 0.01 * len(item["commands"])
    if task == "T8":
        return m + 0.15 + 0.004 * len(item["commands"])
    return m + 1.0


def write_tool(out_dir: pathlib.Path, task: str, coder: str, items: list[dict], demo: bool) -> pathlib.Path:
    payload = {"task": task, "coder": coder, "title": TITLES[task], "demo": demo,
               "codebook": CODEBOOK.read_text(encoding="utf-8"), "items": items}
    blob = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__PAYLOAD__*/", blob)
    path = out_dir / f"{task}_{coder}.html"
    path.write_text(html, encoding="utf-8")
    return path


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    seed = args.seed or cfg.run.seed
    out_dir = pathlib.Path(args.out)
    needed = [DATA_INTERIM / "actions_v2.parquet", DATA_INTERIM / "narrative_spans_v2.parquet",
              DATA_PROCESSED / "claim_alignments_v2.parquet", DATA_INTERIM / "plan_units_v2.parquet"]
    if args.reduce_from:
        src_dir, out = pathlib.Path(args.reduce_from), pathlib.Path(args.reduce_out)
        run.config_block({"from": rel(src_dir), "out": rel(out), "mode": "reduce the returned codes"})
        with run.step("reducing exports and samples", total=1) as st:
            ex = reduce_exports(src_dir / "returns", out / "exports")
            sm = reduce_samples(src_dir / "samples", out / "samples")
            st.detail(f"{len(ex)} exports, {len(sm)} sample files")
        for r in ex:
            run.note(f"{r['file']}: {r['rows_kept']:,} of {r['rows_in']:,} rows kept; dropped: {r['dropped_fields']}")
        for r in sm:
            run.note(f"{r['file']}: {r['rows']:,} rows; dropped columns: {r['dropped_columns']}")
        run.summary({"exports": len(ex), "sample files": len(sm)})
        run.done()
        return 0
    mode = ("T5 only" if args.t5_only else "T7 only" if args.t7_only else "T8 only" if args.t8_only else "all")
    run.config_block({"out": rel(out_dir), "seed": seed, "demo": args.demo, "mode": mode})
    if args.t5_only:
        if not (DATA_DIR / "september" / "plan_coding_completed.csv").exists():
            run.fail("september/plan_coding_completed.csv not found in the data folder", "copy the September outputs there")
        with run.step("T5 from the September plan codes", total=1) as st:
            res = build_t5(run, cfg, out_dir)
            st.detail(f"{res['items']} items of {res['spans']} spans")
        save_json(res, OUT.json("t5_summary.json"), run, manifest=run_manifest(run, cfg))
        save_csv(pd.DataFrame(res["by_status"]), OUT.csv("plan_carryover_summary.csv"), run)
        run.summary({"T5 items": res["items"], **{f"mode {k}": v for k, v in res["modes"].items()}})
        run.done()
        return 0
    if args.t8_only:
        with run.step("T8, the test-claim audit", total=1) as st:
            res = build_t8(run, cfg, out_dir, seed, args.redraw)
            st.detail(f"{res['items']} items, about {round(res['minutes'])} minutes")
        save_json(res, OUT.json("t8_summary.json"), run, manifest=run_manifest(run, cfg))
        run.summary({"T8 items": res["items"], **{f"from {k}": v for k, v in res["by_source"].items()},
                     "minutes (C1)": round(res["minutes"])})
        run.done()
        return 0
    if args.t7_only:
        with run.step("T7 from the abandoned-steps table", total=1) as st:
            res = build_t7(run, cfg, out_dir, seed, args.redraw)
            st.detail(f"{res['items_C1']} items, {res['items_C2']} in the overlap")
        save_json(res, OUT.json("t7_summary.json"), run, manifest=run_manifest(run, cfg))
        run.summary({"T7 items": res["items_C1"], "overlap": res["items_C2"],
                     "minutes (C1)": round(res["minutes_C1"])})
        run.done()
        return 0
    if args.relabel_t3:
        sample_p = out_dir / "samples" / "T3_sample.csv"
        if not sample_p.exists():
            run.fail(f"{rel(sample_p)} not found", "build the tools first")
        t3 = pd.read_csv(sample_p)
        acts = pd.read_parquet(DATA_INTERIM / "actions_v2.parquet",
                               columns=["session_id", "action_index", "fine_type", "irreversible", "irreversible_tight"])
        lab = t3.merge(acts, on=["session_id", "action_index"], how="left")
        lab["label_now"] = np.where(lab.category == "irreversible", np.where(lab.irreversible, "irreversible", "not irreversible"),
                                    lab.fine_type)
        lab["label_changed"] = lab.label_now != lab.category
        lab.drop(columns=["session_id"]).to_csv(out_dir / "samples" / "T3_labels.csv", index=False)
        summary = lab.groupby(["category", "label_now"]).size().rename("items").reset_index()
        save_csv(summary, OUT.csv("t3_relabel.csv"), run)
        run.summary({"T3 items": len(lab), "labels changed": int(lab.label_changed.sum()),
                     "irreversible items also command-position": int((lab.category.eq("irreversible") & lab.irreversible_tight).sum())})
        run.done()
        return 0
    if (out_dir / "samples" / "T1_sample.csv").exists() and not (args.redraw or args.demo):
        run.fail("samples already exist in this folder, and coders may already be using them",
                 "pass --redraw to replace them, or --t5-only to build T5 alone")
    for p in needed:
        if not p.exists():
            run.fail(f"{rel(p)} not found", "run data_processing/01 to 03 first")

    with run.step("loading", total=4) as st:
        actions = pd.read_parquet(needed[0])
        spans = pd.read_parquet(needed[1])
        claims = pd.read_parquet(needed[2])
        plans = pd.read_parquet(needed[3])
        reports = spans[(spans.span_role == "retrospective") & (spans.n_chars >= 20)].copy()
        st.detail(f"{len(reports):,} reports")

    with run.step("drawing samples") as st:
        samples = draw_samples(actions, reports, claims, seed, plans)
        st.detail(", ".join(f"{k} {len(v)}" for k, v in samples.items()))

    with run.step("building items and tools") as st:
        items = build_items(samples, actions, reports, claims)
        (out_dir / "samples").mkdir(parents=True, exist_ok=True)
        (out_dir / "returns").mkdir(parents=True, exist_ok=True)
        dirs = {c: out_dir / f"for_{c}" for c in ("C1", "C2")}
        for d in dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        rows = []
        for task, df in samples.items():
            df.drop(columns=["text"], errors="ignore").to_csv(out_dir / "samples" / f"{task}_sample.csv", index=False)
            all_items = items[task]
            overlap_ids = set(df.loc[df.overlap, "item_id"])
            c2 = [i for i in all_items if i["id"] in overlap_ids]
            run.wrote(write_tool(dirs["C1"], task, "C1", all_items, args.demo))
            run.wrote(write_tool(dirs["C2"], task, "C2", c2, args.demo))
            rows.append({"task": task, "n_items_C1": len(all_items), "n_items_C2": len(c2),
                         "minutes_C1": sum(minutes(task, i) for i in all_items),
                         "minutes_C2": sum(minutes(task, i) for i in c2)})
        for coder, d in dirs.items():
            lines = "\n".join(f"  {r['task']}_{coder}.html  {TITLES[r['task']]}: {r[f'n_items_{coder}']} items, "
                              f"about {round(r[f'minutes_{coder}']):d} minutes" for r in rows)
            (d / "HOW_TO_CODE.txt").write_text(HOW_TO.format(coder=coder, tasks=lines), encoding="utf-8")
            with zipfile.ZipFile(out_dir / f"coding_{coder}.zip", "w", zipfile.ZIP_DEFLATED) as z:
                for f in sorted(d.iterdir()):
                    z.write(f, f"for_{coder}/{f.name}")
            run.wrote(out_dir / f"coding_{coder}.zip")
        st.detail(f"{len(rows) * 2} HTML files")

    with run.step("writing outputs") as st:
        table = pd.DataFrame(rows)
        save_csv(table, OUT.csv("coding_tool_summary.csv"), run)
        save_json({"tasks": rows, "assumptions": {"reading_chars_per_minute": READ_CHARS_PER_MIN,
                                                  "note": "minutes are planning estimates from item sizes"}},
                  OUT.json("coding_tool_summary.json"), run, manifest=run_manifest(run, cfg, inputs=needed))
        save_txt("\n".join(f"{r['task']}: C1 {r['n_items_C1']} items, {r['minutes_C1']:.0f} min; "
                           f"C2 {r['n_items_C2']} items, {r['minutes_C2']:.0f} min" for r in rows)
                 + f"\ntotal: C1 {table.minutes_C1.sum():.0f} min, C2 {table.minutes_C2.sum():.0f} min",
                 OUT.txt("coding_tool_summary.txt"), run)
        st.detail("csv + json + txt")

    run.summary({r["task"]: f"{r['n_items_C1']} items" for r in rows})
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
