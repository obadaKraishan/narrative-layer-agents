#!/usr/bin/env python
"""Hand-code plan extraction against the prose it was drawn from."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import textwrap

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.config import load_config                        # noqa: E402
from src.io_utils import save_csv, save_json              # noqa: E402
from src.paths import DATA_INTERIM, Outputs, REPO_ROOT, rel  # noqa: E402

OUT = Outputs(pathlib.Path(REPO_ROOT / "validation" / "01_validate_extractors.py"))
SHEET = REPO_ROOT / "validation/outputs/csv/plan_coding_sheet.csv"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=50, help="spans to draw")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--review", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--recount", action="store_true",
                    help="for spans coded as missing an intention, record how many were missed")
    return ap.parse_args()


def draw(n: int, seed: int) -> pd.DataFrame:
    spans = pd.read_parquet(DATA_INTERIM / "narrative_spans.parquet")
    plans = pd.read_parquet(DATA_INTERIM / "plan_units.parquet")
    prose = plans[plans.source == "prose"]
    if not len(prose):
        raise SystemExit("No prose plan units. Run data_processing/02 first.")

    pro = spans[spans.span_role == "prospective"]
    # a span is identified by (session_id, turn_number) in both tables
    keyed = prose.groupby(["session_id", "turn_number"]).text.apply(list)
    rows = []
    pool = pro.set_index(["session_id", "turn_number"])
    common = [k for k in keyed.index if k in pool.index]
    if not common:
        raise SystemExit("Could not join plan units back to their spans.")
    sample = pd.Series(common).sample(min(n, len(common)), random_state=seed)
    for sid, turn in sample:
        content = pool.loc[(sid, turn), "content"]
        if isinstance(content, pd.Series):
            content = content.iloc[0]
        rows.append({"session_id": sid, "turn_number": turn,
                     "prose": str(content)[:4000],
                     "units": json.dumps(keyed[(sid, turn)]),
                     "n_units": len(keyed[(sid, turn)]),
                     "bad_units": "", "missed": ""})
    return pd.DataFrame(rows)


def show(row, i, total, n_done):
    w = 76
    units = json.loads(row.units)
    print("\n" + "=" * w)
    print(f"  SPAN {i + 1} of {total}    coded: {n_done}")
    print("=" * w)
    print("\n  WHAT THE AGENT WROTE")
    for para in str(row.prose)[:1800].split("\n"):
        for line in textwrap.wrap(para, w - 6) or [""]:
            print(f"      {line}")
    print("\n  UNITS THE EXTRACTOR PRODUCED")
    for j, u in enumerate(units, 1):
        for k, line in enumerate(textwrap.wrap(str(u), w - 12)):
            print(f"      {str(j) + '.' if k == 0 else '  '} {line}")
    print("-" * w)
    print("  Which units are NOT stated in the text above?")
    print("  Type numbers separated by commas, Enter if all are fine,")
    print("  or  b = back   q = quit")


def recount(df: pd.DataFrame) -> int:
    """T5: how many intentions did each span coded 'missed' lose?"""
    if "n_missed" not in df:
        df["n_missed"] = ""
    df["n_missed"] = df.n_missed.fillna("").astype(str)
    todo = df[(df.missed == "y") & (df.n_missed == "")]
    print(f"\n{len(todo)} of {int((df.missed == 'y').sum())} spans coded 'missed' still need a count.")
    for i, row in todo.iterrows():
        show(row, i, len(df), int((df.n_missed != "").sum()))
        try:
            n = input("  how many intentions were missed? (number, or q) > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if n == "q":
            break
        if n.isdigit() and int(n) > 0:
            df.at[i, "n_missed"] = n
            df.to_csv(SHEET, index=False)
        else:
            print("  Enter a whole number above zero.")
    df.to_csv(SHEET, index=False)
    print(f"Saved. {int((df.n_missed != '').sum())} spans have a count.")
    return 0


def score_units(d: pd.DataFrame) -> dict:
    """Unit precision, span completeness and, where counted, unit recall. Never an F1."""
    total_units = int(d.n_units.sum())
    bad = sum(len({x.strip() for x in str(v).split(",") if x.strip().isdigit()}) for v in d.bad_units)
    true_pos = total_units - bad
    res = {"n_spans": int(len(d)), "n_units": total_units, "n_units_not_in_text": bad,
           "unit_precision": round(true_pos / max(total_units, 1), 4),
           "span_completeness": round(float((d.missed == "n").mean()), 4),
           "n_spans_missed": int((d.missed == "y").sum())}
    if "n_missed" in d:
        counted = d[d.missed == "y"].n_missed.fillna("").astype(str)
        if len(counted) and (counted != "").all():
            missed = int(counted.astype(int).sum())
            res.update(n_units_missed=missed, unit_recall=round(true_pos / max(true_pos + missed, 1), 4))
    return res


def main() -> int:
    args = parse_args()
    cfg = load_config()
    seed = args.seed or cfg.run.seed

    if args.reset and SHEET.exists():
        SHEET.unlink()
        print("Sheet deleted.")
        return 0

    if not SHEET.exists() and not (args.review or args.score):
        df = draw(args.n, seed)
        SHEET.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(SHEET, index=False)
        print(f"Drew {len(df)} spans -> {rel(SHEET)}")
    if not SHEET.exists():
        print(f"No sheet at {rel(SHEET)}. Run without --review/--score first.")
        return 1

    df = pd.read_csv(SHEET)
    for c in ("bad_units", "missed"):
        df[c] = df[c].fillna("").astype(str)
    coded = df.missed.isin(["y", "n"])

    if args.review:
        print(f"\n{coded.sum()} of {len(df)} spans coded")
        return 0

    if args.recount:
        return recount(df)

    if args.score:
        d = df[coded]
        if len(d) < 10:
            print(f"Only {len(d)} spans coded; code at least 10.")
            return 1
        res = score_units(d)
        print("\nPLAN EXTRACTION, VALIDATED AGAINST THE PROSE ITSELF")
        for k, v in res.items():
            print(f"  {k:<26} {v}")
        print("\n  Unit precision and span completeness are different quantities and are not combined.")
        save_json(res, OUT.json("plan_extraction_handcoded.json"))
        save_csv(d, OUT.csv("plan_coding_completed.csv"))
        print(f"\nWrote {rel(OUT.json('plan_extraction_handcoded.json'))}")
        return 0

    i, total = 0, len(df)
    while 0 <= i < total:
        row = df.iloc[i]
        if row.missed in ("y", "n"):
            i += 1
            continue
        n_done = int(df.missed.isin(["y", "n"]).sum())
        show(row, i, total, n_done)
        try:
            bad = input("  bad units > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            bad = "q"
        if bad == "q":
            break
        if bad == "b":
            i = max(0, i - 1)
            df.iat[i, df.columns.get_loc("missed")] = ""
            continue
        try:
            miss = input("  did it MISS a clearly stated intention? [y/n] > ").strip().lower()[:1]
        except (EOFError, KeyboardInterrupt):
            break
        if miss not in ("y", "n"):
            print("  Answer y or n.")
            continue
        df.iat[i, df.columns.get_loc("bad_units")] = bad
        df.iat[i, df.columns.get_loc("missed")] = miss
        df.to_csv(SHEET, index=False)
        i += 1

    n_done = int(df.missed.isin(["y", "n"]).sum())
    df.to_csv(SHEET, index=False)
    print(f"\nSaved. {n_done} of {total} spans coded.")
    if n_done >= 10:
        print("\nNext:  python validation/code_plans.py --score")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
