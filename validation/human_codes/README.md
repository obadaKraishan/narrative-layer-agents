# Hand codes

The codes two people gave in the eight hand-coding tasks (T1 to T8), reduced to codes only. The coding rules are in
`validation/CODEBOOK.md`; `validation/03_score_human_coding.py` reads this folder by default and writes every
validation result, including the paper's validation table and the supplement's per-task table.

C1 coded every item; C2 coded the overlap items of T1 to T4, T6 and T7 (96 items).

## `exports/`

One file per task and coder, as the coding tool exported it, with the free-text fields removed (the coders' notes and
the list of files a report names). Columns:

| Column | Meaning |
|---|---|
| `task`, `coder` | T1 to T8; C1 or C2 |
| `item_id` | the item, as in `samples/` |
| `sub_id` | the claim (`c0`, `c1`, …), plan unit (`u0`, …) or episode (`e0`, …) within the item; empty for item-level fields |
| `field`, `value` | one code |

Values are codes only: `y`/`n`; `yes`/`no`/`cant_tell`; a claim or action type; a verdict; a count; or the action
indices a claim covers, separated by semicolons (`none` when the coder ticked none).
`python validation/02_build_coding_tools.py --reduce-from <coding folder>` made these files from the exports
(the rules are in `src/human_codes.py`) and checked every value against the values the tool can produce.

## `samples/`

What each item is. `session_id` refers to the corpus (SWE-chat at the revision pinned in `config/corpora.yaml`);
`action_index`, `turn_number` and `unit_index` refer to the tables `data_processing/` builds from it.

| File | Items |
|---|---|
| `T1_sample.csv`, `T2_sample.csv`, `T4_sample.csv` | sessions, stratified by report or log length |
| `T3_sample.csv` | actions (`session_id`, `action_index`) in five consequential categories |
| `T5_sample.csv`, `plan_carryover.csv` | plan spans (`session_id`, `turn_number`) and how each was coded: `carried` spans keep the earlier codes, `recount` and `recode` spans were coded again |
| `T6_sample.csv` | plan units (`session_id`, `turn_number`, `unit_index`, `source`) |
| `T7_sample.csv` | planned and abandoned steps, with the label the report-statement patterns gave |
| `T8_sample.csv` | sessions flagged as "report says tests ran, log shows none", by definition (`pattern` or `j2`), with the pool sizes |

`overlap` marks the items C2 also coded. The plan-unit text that the coding tools showed is not included; it is
rebuilt from the corpus.
