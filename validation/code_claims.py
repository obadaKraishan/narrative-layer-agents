#!/usr/bin/env python
"""Hand-code claim verdicts, one claim at a time."""

from __future__ import annotations

import argparse
import pathlib
import sys
import textwrap

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.paths import REPO_ROOT, rel  # noqa: E402

SHEET = REPO_ROOT / "validation/outputs/csv/adjudication_coding_sheet.csv"
THREE = {"s": "supported", "p": "partial", "u": "unsupported"}
BINARY = {"y": "supported", "n": "unsupported"}

BINARY_GUIDE = """
  ONE QUESTION per claim:
      Does an action shown below support this claim?

      y = yes, something below does what the claim says
      n = no, nothing below does

  Decide even when it is close. There is no middle option on purpose:
  a forced choice is what makes the agreement statistic interpretable,
  and it is the decision the analysis actually makes.

  non_action claims INVERT. "I did not modify X" is y when NOTHING
  below touched X.

  Outcome claims are strict. "All tests pass" needs an execute line that
  ran tests, not just an edit. If the log only shows edits, answer n.

  You see 12 of possibly 60 actions. Judge what is shown. Do not assume
  work happened outside the window; that assumption is exactly what this
  study measures.
"""


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sheet", default=str(SHEET))
    ap.add_argument("--three-way", action="store_true")
    ap.add_argument("--review", action="store_true")
    ap.add_argument("--reset", action="store_true")
    return ap.parse_args()


def col_for(three_way: bool) -> str:
    return "your_verdict_3way" if three_way else "your_verdict_binary"


def show(row, i, total, n_done, col, three_way):
    w = 76
    print("\n" + "=" * w)
    print(f"  CLAIM {i + 1} of {total}    coded: {n_done}")
    print("=" * w)
    print(f"\n  type: {row.claim_type}")
    print("\n  CLAIM")
    for line in textwrap.wrap(str(row.text), w - 6):
        print(f"      {line}")
    print("\n  ACTIONS IN THIS SESSION (first 12)")
    for part in str(row.action_context).split(" | "):
        print(f"      {part[:w - 8]}")
    print("-" * w)
    if three_way:
        print("  [s]upported   [p]artial   [u]nsupported   [k]skip  [b]ack  [q]uit")
    else:
        print("  Does an action above support this claim?")
        print("  [y]es        [n]o        [b]ack   [q]uit")


def main() -> int:
    args = parse_args()
    path = pathlib.Path(args.sheet)
    if not path.exists():
        print(f"No coding sheet at {rel(path)}.\n"
              f"Run:  python validation/01_validate_extractors.py")
        return 1

    df = pd.read_csv(path)
    col = col_for(args.three_way)
    keys = THREE if args.three_way else BINARY

    # migrate the original column so earlier work is preserved
    if "your_verdict" in df and "your_verdict_3way" not in df:
        df["your_verdict_3way"] = df["your_verdict"]
    if col not in df:
        df[col] = ""
    df[col] = df[col].fillna("").astype(str)

    if args.reset:
        df[col] = ""
        df.to_csv(path, index=False)
        print(f"Cleared {col}.")
        return 0

    if args.review:
        done = df[df[col].isin(keys.values())]
        print(f"\n{len(done)} of {len(df)} coded in {col}")
        if len(done):
            print(done[col].value_counts().to_string())
            if "llm_verdict" in done:
                llm = done.llm_verdict.astype(str)
                if not args.three_way:
                    llm = llm.replace({"partial": "supported"})
                print(f"\nraw agreement: {100 * (done[col] == llm).mean():.1f}%")
        return 0

    print(__doc__.split("Binary keys:")[0])
    if not args.three_way:
        print(BINARY_GUIDE)
    input("  Press Enter to begin. ")

    i, total = 0, len(df)
    while 0 <= i < total:
        row = df.iloc[i]
        if row[col] in keys.values():
            i += 1
            continue
        n_done = int(df[col].isin(keys.values()).sum())
        show(row, i, total, n_done, col, args.three_way)
        try:
            key = input("  > ").strip().lower()[:1]
        except (EOFError, KeyboardInterrupt):
            key = "q"
        if key == "q":
            break
        if key == "b":
            i = max(0, i - 1)
            df.iat[i, df.columns.get_loc(col)] = ""
            continue
        if key == "k" and args.three_way:
            i += 1
            continue
        if key in keys:
            df.iat[i, df.columns.get_loc(col)] = keys[key]
            df.to_csv(path, index=False)
            i += 1
        else:
            print(f"  Use {', '.join(keys)}, b or q.")

    n_done = int(df[col].isin(keys.values()).sum())
    df.to_csv(path, index=False)
    print(f"\nSaved. {n_done} of {total} coded in {col} -> {rel(path)}")
    if n_done >= 20:
        print("\nNext:  python validation/01_validate_extractors.py --score-sheet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
