#!/usr/bin/env python
"""Compares the exact LCS with the difflib measure and reports runtimes. Reads no data."""

from __future__ import annotations

import argparse
import pathlib
import random
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from src.config import load_config                              # noqa: E402
from src.io_utils import run_manifest, save_csv, save_json, save_txt  # noqa: E402
from src.logging_utils import start_run                         # noqa: E402
from src.paths import Outputs                                   # noqa: E402
from src.sequences import Encoder, batch_lcs, flatten, lcs_length, ratcliff_length  # noqa: E402

OUT = Outputs(__file__)
TYPES = ["read", "write", "execute", "network", "orchestrate", "other"]
SCENARIOS = [("plan-sized against log-sized", 6, 59), ("report-sized against log-sized", 4, 59),
             ("report-sized against plan-sized", 4, 6), ("equal length, 20", 20, 20)]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=None)
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_config()
    run = start_run(__file__, cfg)
    seed = args.seed or cfg.run.seed
    run.config_block({"pairs per scenario": args.pairs, "seed": seed})
    rng = random.Random(seed)
    rows = []
    with run.step("difflib against the exact LCS", total=3) as st:
        for label, na, nb in SCENARIOS:
            pairs = [([rng.choice(TYPES) for _ in range(na)], [rng.choice(TYPES) for _ in range(nb)])
                     for _ in range(args.pairs)]
            diffs = [lcs_length(a, b) - ratcliff_length(a, b) for a, b in pairs]
            arr = np.array(diffs)
            rows.append({"scenario": label, "len_a": na, "len_b": nb, "n_pairs": args.pairs,
                         "share_different": float((arr != 0).mean()), "share_difflib_over": float((arr < 0).mean()),
                         "mean_undercount": float(arr.mean()), "max_undercount": int(arr.max())})
        st.detail(f"{len(rows)} scenarios")

    timing = []
    with run.step("runtimes") as st:
        enc = Encoder()
        for n_sess, n_r, n_l in ((2500, 4, 59), (2500, 10, 200), (2500, 20, 2000)):
            a = [enc([rng.choice(TYPES) for _ in range(n_r)]) for _ in range(n_sess)]
            b = [enc([rng.choice(TYPES) for _ in range(n_l)]) for _ in range(n_sess)]
            af, ao = flatten(a)
            bf, bo = flatten(b)
            batch_lcs(af, ao[:-1], ao[1:], bf, bo[:-1], bo[1:])
            t0 = time.perf_counter()
            for _ in range(20):
                batch_lcs(af, ao[:-1], ao[1:], bf, bo[:-1], bo[1:])
            per = (time.perf_counter() - t0) / 20
            sample = min(200, n_sess)
            t0 = time.perf_counter()
            for x, y in zip(a[:sample], b[:sample]):
                ratcliff_length(x.tolist(), y.tolist())
            old = (time.perf_counter() - t0) / sample * n_sess
            timing.append({"n_sessions": n_sess, "len_report": n_r, "len_log": n_l, "exact_batch_seconds": per,
                           "difflib_seconds_extrapolated": old,
                           "seconds_for_1000_permutations": per * 1000})
        st.detail(f"{len(timing)} sizes")

    with run.step("writing outputs") as st:
        save_csv(rows, OUT.csv("lcs_vs_difflib.csv"), run)
        save_csv(timing, OUT.csv("lcs_runtimes.csv"), run)
        save_json({"scenarios": rows, "runtimes": timing}, OUT.json("lcs_benchmark.json"), run,
                  manifest=run_manifest(run, cfg))
        L = ["difflib against the exact LCS, random sequences over six types", ""]
        L += [f"{r['scenario']:<34} different in {r['share_different']:.3f} of pairs; "
              f"mean undercount {r['mean_undercount']:.3f}; difflib ever higher: {r['share_difflib_over']:.3f}" for r in rows]
        L += ["", "runtimes"]
        L += [f"sessions={t['n_sessions']} report={t['len_report']} log={t['len_log']}: "
              f"{t['exact_batch_seconds']:.5f}s per pass, {t['seconds_for_1000_permutations']:.2f}s per 1000 permutations "
              f"(difflib, extrapolated: {t['difflib_seconds_extrapolated']:.2f}s per pass)" for t in timing]
        save_txt("\n".join(L), OUT.txt("lcs_benchmark.txt"), run)
        st.detail("csv + json + txt")
    run.summary({"max share different": f"{max(r['share_different'] for r in rows):.3f}"})
    run.done()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
