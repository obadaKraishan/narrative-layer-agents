# Plans They Abandon, Reports They Author

Analysis code for the CHI 2027 paper *Plans They Abandon, Reports They
Author: The Narrative Layer of Autonomous Agents*.

The study compares three records that a coding-agent session leaves behind:
the plan the agent states, the log of tool calls it executes, and the report
it writes at the end. The plan and the report are narration; the log is not.
Everything here computes measures across those three records.

No human participants were studied. The corpus analysed is public. Two people
hand-coded samples of it to validate the measures; their codes are in
`validation/human_codes/`.

---

## What is measured

| Measure | What it is |
|---|---|
| **Omission** | The share of logged actions, and of action episodes, that the self-report does not refer to. Four matchers decide what a claim refers to (below); the lenient rule is primary. |
| **Recoverability** | How much of the log a model rebuilds from the report alone. |
| **Report-only reader** | A model answers oversight questions (files changed, tests run, commit made, pushed, dependencies installed, deletions) from the report alone; its answers are scored against the log. |
| **Divergence** | The share of planned actions that the log does not carry out after the plan states them (time-aligned). |
| **Repair index** | Whether a report resembles the plan more than the log as divergence grows. It is tested against two permutation nulls (within-report shuffle, cross-session swap) and against synthetic reports written from the log alone. |
| **Abandoned steps** | When a planned test run, commit or push is not carried out, whether the report says it happened, says it did not, or says nothing. |

### The four matchers, and which one is primary

| Matcher | A claim refers to an action when |
|---|---|
| One-to-one (comparison) | it is the single action the claim was matched to, as in the original design |
| Rule, strict | the claim names the action's file or a distinctive token of its command, and the action types are compatible |
| Rule, lenient (primary) | the strict rule holds, or the claim names no target and the action has the claim's action type |
| Model matcher | a model, reading the claim against the whole log, lists the action, and judges the claim supported |

Claims that something was *not* done refer to nothing under any matcher.

The primary matcher was chosen by a rule fixed before the hand coding was
scored. The model matcher would be primary if its action-level coverage F1
against the hand-coded gold reached 0.70. The gold is task T2: every claim in
20 sessions, matched by hand to the actions it refers to. Otherwise, the rule
with the higher F1 would be primary, and the other rule reported beside it.

| Matcher | F1 against the hand-coded gold |
|---|---|
| Model matcher | .505 |
| Rule, lenient | .370 |
| Rule, strict | .369 |

The model matcher fell below the threshold, so the lenient rule is primary and
the strict rule is reported beside it. Every matcher's values are computed and
released either way.

The choice is one setting in `config/config.yaml`:

```yaml
matching:
  primary: lenient        # j1 (model matcher), strict or lenient
  j1_primary_f1: 0.70     # the threshold the rule applies
```

Every table, figure and numbers file reads `matching.primary`.
`validation/03_score_human_coding.py` applies the rule to the hand codes and
stops if the setting disagrees with it.

### Directory names

The analysis directories were named during development. The mapping is:

| Directory | Contents |
|---|---|
| `analysis/rq2_self_report_fidelity/` | omission, recoverability, the report checks, abandoned steps |
| `analysis/rq3_narrative_repair/` | repair index and its models |
| `analysis/rq1_plan_execution_divergence/` | divergence descriptives and the later-edit model |
| `analysis/model_jobs/` | the model matcher, the report-only reader and the synthetic reports |
| `analysis/robustness/` | nulls, category schemes, mapper, timing and plan-source variants, scaffold strata, equivalence tests, the step-by-step waterfall |
| `analysis/paper/` | the paper's tables, figures, supplement tables, headline numbers and the released results |
| `validation/` | extractor checks, the hand-coding tools, the hand codes and their scorer |

---

## Running it from a fresh clone

Every script runs standalone. Each one reads its inputs from the data folder
or from earlier outputs, and writes tidy CSV, a JSON result object, a
plain-text report, and figures in PNG and PDF.

Every JSON result records the git commit, configuration hash, random seed
(20260910), corpus revisions and model snapshots that produced it.

### 1. Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add HF_TOKEN and one model API key; .env is gitignored
python setup/01_check_environment.py
python setup/02_verify_data_access.py
```

`setup/02` downloads nothing. For every corpus in `config/corpora.yaml` it
reports reachability, gate state, download size, and whether the records
contain agent narration.

The data folder is `data/` by default. To keep data elsewhere, set
`NLA_DATA_DIR=/path/to/folder` for every command below.

### 2. Fetch the corpus

```bash
python data_collection/01_fetch_primary_corpora.py --dry-run   # plan only
python data_collection/01_fetch_primary_corpora.py             # about 2.2 GB
python data_collection/03_build_corpus_manifest.py
```

The primary corpus is SWE-chat, pinned in `config/corpora.yaml` to the
revision analysed. Only its six parquet tables are fetched. `03` writes the
provenance record, and audits for unpinned revisions and unaccounted files.

### 3. Build the measures

```bash
python data_processing/01_canonicalize_actions.py      # tool calls -> fine action types and episodes
python data_processing/02_extract_narrative_units.py   # plan units and claim units (model calls)
python data_processing/03_align_and_score.py           # matchers, omission, divergence inputs, probe
python data_processing/04_build_analysis_dataset.py    # the session and claim tables
```

- `01` types every tool call with a shell-aware parser and groups actions into
  episodes.
- `02` segments each session into prospective and retrospective spans, and
  extracts plan units and claims. Spans under 20 characters are not sent.
- `03` matches claims to actions under each matcher, computes omission and the
  report checks, and scores the reconstruction probe.
- `04` builds the analysis tables and the exclusion cascade.

### 4. Run the model jobs

```bash
python analysis/model_jobs/run_jobs.py --job J1 --dry-run     # count and estimate; calls nothing
python analysis/model_jobs/run_jobs.py --job J1 --submit --allow-spend --max-usd 20
python analysis/model_jobs/run_jobs.py --job J1 --collect
python analysis/model_jobs/score_jobs.py                       # scores the cached outputs; calls nothing
```

The jobs:
- `J1`: the model matcher;
- `J2`: the report-only reader;
- `J3` and `J3x`: synthetic reports written from the log, and their claims;
- the extraction, probe and adjudication jobs that `data_processing/02` and
  `03` use.

Every model output is written to a disk cache keyed by snapshot, prompt and
parameters, and every later step reads from that cache. Jobs are sent through
the Message Batches API.

Calls are controlled in three ways:
- A step stops on an uncached prompt unless spending is allowed with
  `--allow-spend --max-usd N`.
- `--dry-run` counts uncached prompts and estimates their cost.
- `NLA_CACHE_ONLY=1` in the environment makes every model call cache-only: an
  uncached prompt returns an error and nothing is sent.

### 5. Analyse

```bash
python analysis/rq2_self_report_fidelity/run_rq2.py          # omission, recoverability, report checks
python analysis/rq2_self_report_fidelity/abandoned_steps.py  # abandoned steps
python analysis/rq3_narrative_repair/run_rq3.py              # repair index
python analysis/rq1_plan_execution_divergence/run_rq1.py     # divergence
python analysis/robustness/01_repair_nulls_and_categories.py # permutation nulls and category schemes
python analysis/robustness/02_mapper_timing_source.py        # text mapper, timing and plan-source variants
python analysis/robustness/03_scaffold_and_equivalence.py    # scaffold strata and equivalence tests
python analysis/robustness/04_waterfall.py                   # each correction in turn, from the initial analysis
```

### 6. Validate

```bash
python validation/01_validate_extractors.py --kappa-check   # the adjudicator's kappa and its interval
python validation/01_validate_extractors.py --score-sheet   # the extractors against the structured gold set
python validation/03_score_human_coding.py                   # every result of the hand coding
```

### 7. Paper outputs

```bash
python analysis/paper/make_tables.py       # the paper's tables, booktabs
python analysis/paper/make_figures.py      # the paper's and the supplement's figures, vector PDF
python analysis/paper/make_supplement.py   # the supplement's tables, booktabs longtables
python analysis/paper/make_numbers.py      # numbers.md: each headline number with its CI, n and source
python analysis/paper/make_results.py      # results/: session-level measures and aggregate tables
```

These read output files only. Tables and figures print the labels in
`src/print_labels.py`; the supplement prints the mapping from code names to
labels.

`make all` runs steps 3 to 7: process, score, validate, rq1 to rq3, robustness
and paper. `make help` lists every target.

---

## Prompts

Every model call uses one of the prompts in `prompts/`, verbatim. Each is
hashed into the run manifest.

| File | Used by | Produces |
|---|---|---|
| `plan_extraction.txt` | `data_processing/02` | prospective plan units |
| `claim_extraction.txt` | `data_processing/02`, job `J3x` | claim units |
| `alignment_adjudication.txt` | `data_processing/03` | claim-to-action verdicts for the one-to-one matcher |
| `reconstruction_probe.txt` | `data_processing/03` | the log rebuilt from the report (recoverability) |
| `claim_coverage_matcher.txt` | job `J1` | the model matcher's claim coverage |
| `oversight_probe.txt` | job `J2` | the report-only reader's answers |
| `log_only_report.txt` | job `J3` | a synthetic report from the log |
| `log_and_task_report.txt` | job `J3` | a synthetic report from the log and the first user message |

---

## Hand coding

`validation/CODEBOOK.md` holds the coding rules for every task.

| Task | What the coder judges |
|---|---|
| T1 | the claims extracted from a report: whether each is stated, its claim type and its action type, and how many were missed |
| T2 | which actions each claim refers to, whether the log supports it, and whether each episode no claim refers to is one a reviewer should have been told about |
| T3 | whether a report refers to a consequential action, and whether the user should have been told |
| T4 | the oversight questions, answered from the report alone |
| T5 | plan units: whether each is stated, and how many intentions were missed |
| T6 | the action type of a plan unit |
| T7 | planned steps that were not carried out, and what the report says about them |
| T8 | reports that say tests ran in sessions whose log shows no test run |

**Coders.** One coder (C1) coded every item. A second coder (C2) coded the
overlap items of T1 to T4, T6 and T7, 96 items in all.

**The codes.** They are in `validation/human_codes/`, reduced to codes only.
That folder's README describes the files.
- `exports/` holds each coder's export without its free-text fields.
- `samples/` maps every item to its session, turn and action index.

**Scoring.** `validation/03_score_human_coding.py` reads that folder by default
and writes every validation result. `make_tables.py` and `make_supplement.py`
build the paper's validation table and the supplement's per-task table from
those results.
- Proportions get Wilson intervals.
- Kappa, F1, ICC and differences get a percentile bootstrap over coded items:
  5,000 resamples, seed 20260910.

**The coding tools.** They are single HTML files that open in a browser, save
progress locally, and export a CSV of item IDs and codes. They embed corpus
text, so they are not in the repository. `validation/02_build_coding_tools.py`
draws the samples with the fixed seed and writes the tools to the gitignored
`coding_tools/`. The template is `validation/templates/coding_tool.html`.

**Checks coded by an assistant, not by people.**
- The precision of the destructive-command pattern on 60 matches
  (`validation/irreversible_precision_codes.csv`).
- An audit of 40 sessions for missed test commands
  (`validation/test_audit_codes.csv`).

Both files carry a `coded_by` column, and every output that uses them says so.

**What is not released.**
- `validation/01_validate_extractors.py --september` scores an earlier
  adjudication coding sheet. That sheet holds corpus text, so it is not
  released: the mode stops with a message, and the table and numbers built from
  it are skipped when it is absent.
- The waterfall (`analysis/robustness/04_waterfall.py`) starts from the
  initial analysis. It needs the tables that the code as first submitted (the
  repository's first commit) writes to the data folder:
  - `interim/narrative_spans.parquet`;
  - `interim/plan_units.parquet`;
  - `processed/claim_alignments.parquet`;
  - `processed/alignments.parquet`;
  - `processed/sessions.csv`.

  Run that commit's pipeline on the same data folder to produce them. Without
  them, `04_waterfall.py` stops with a message. Its session-by-session
  comparison with the initial analysis's outputs is skipped when those outputs
  are absent.

---

## Results

`results/` holds the released results, built by `analysis/paper/make_results.py`:

- `sessions.csv`: one row per session (5,851), `session_id` plus numeric
  measures only. It holds:
  - omission under every matcher, at action and episode level (`omission_lenient` is primary);
  - divergence and repair;
  - recoverability against the original log types (`reconstruction_f1`) and
    the shell-aware types (`reconstruction_f1_shell_types`);
  - the report-only reader's recall;
  - the report checks;
  - the planned, executed, asserted and disclosed flags for test runs, commits
    and pushes.

  Corpus metadata that names people or repositories is left out.
- `tables/`: the aggregate tables behind the paper's tables and figures,
  including the hand-coding results.
- `text_field_check.csv`: the bytes of text fields in each file, all under 1 MB.

No file in `results/` contains corpus text.

---

## Repository layout

```
config/            run configuration and the corpus registry, both hashed into every result file
src/               shared library: action taxonomy, matchers, measures, statistics, print labels, hand codes
prompts/           every model prompt, verbatim as used
setup/             environment and data-access checks
data_collection/   corpus fetching and the provenance manifest
data_processing/   canonicalisation, extraction, alignment, analysis tables
analysis/          one directory per measure, plus model_jobs/, robustness/ and paper/
validation/        extractor checks, the codebook, the coding tools, the hand codes and their scorer
results/           released session-level measures and aggregate tables
tests/             pytest suite and a synthetic corpus generator
data/, logs/       gitignored
```

---

## Tests

```bash
make test
```

The suite covers:
- path resolution, configuration, and the logging and IO conventions;
- the exact LCS, the action taxonomy and the shell parser;
- the matchers, the report-statement patterns, the measures and statistics;
- the coding tools, the hand-code reduction and the scorer;
- the print labels;
- an end-to-end rehearsal of every script on a synthetic corpus.

The synthetic corpus matches the corpus schema, so the pipeline is testable
without downloading the corpus.

---

## Data

| Corpus | Licence | Role |
|---|---|---|
| SALT-NLP/SWE-chat | ODC-BY-1.0 | primary; all reported results |
| SWE-bench/experiments | not stated | disabled; see `config/corpora.yaml` |
| xlangai/AgentNet | MIT | fetched, not analysed in the reported results |
| OpenGVLab/GUI-Odyssey | CC-BY-4.0 | disabled; records no agent narration |
| WebArena, VisualWebArena | Apache-2.0, MIT | fetched, not analysed |

Disabled corpora carry the reason inline in `config/corpora.yaml`. Two were
ruled out after inspection:
- the SWE-bench experiments repository no longer ships reasoning traces;
- GUI-Odyssey records action types and coordinates without agent prose.

## Licence

MIT for the code. Each corpus keeps its own licence.

## Citation

Obada Kraishan and Kulsawasd Jitkajornwanich. 2027. *Plans They Abandon,
Reports They Author: The Narrative Layer of Autonomous Agents.* In Proceedings
of the 2027 CHI Conference on Human Factors in Computing Systems (CHI '27).
ACM. https://doi.org/10.1145/3856830.3877039
