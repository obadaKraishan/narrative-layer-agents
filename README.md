# Plans They Abandon, Reports They Author

Analysis code for the CHI 2027 submission *Plans They Abandon, Reports They
Author: The Narrative Layer of Autonomous Agents*.

Anonymised for review.

The study compares three records that a coding-agent session leaves behind:
the plan the agent states, the log of tool calls it executes, and the report
it writes at the end. The plan and the report are narration; the log is not.
Everything here computes measures across those three records.

No human participants were involved. The corpus analysed is public.

---

## What the paper asks

| | Question | Measures |
|---|---|---|
| **RQ1** | How much of what an agent does appears in its self-report? | omission, recoverability |
| **RQ2** | Does the report drift toward the stated plan as execution diverges from it? | repair index, divergence |

### Directory names and paper sections

The analysis directories were named during development and do not line up
one-to-one with the paper's sections. The mapping is:

| Directory | Feeds |
|---|---|
| `analysis/rq2_self_report_fidelity/` | Paper §6.1, RQ1 (omission and recoverability) |
| `analysis/rq3_narrative_repair/` | Paper §6.2, RQ2 (repair) |
| `analysis/rq1_plan_execution_divergence/` | Paper §6.2.1 (divergence descriptives and the reported null) |
| `validation/` | Paper §5 |

Directory names are unchanged so that output files match the paths recorded
in the analysis logs.

---

## Reproducing the analysis

### 1. Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then add your keys; .env is gitignored
python setup/01_check_environment.py
python setup/02_verify_data_access.py
```

`setup/02` downloads nothing. For every corpus in `config/corpora.yaml` it
reports reachability, gate state, download size, and whether the records
contain agent narration.

### 2. Fetch the corpus

```bash
python data_collection/01_fetch_primary_corpora.py --dry-run   # plan only
python data_collection/01_fetch_primary_corpora.py             # ~2.2 GB
python data_collection/03_build_corpus_manifest.py
```

The primary corpus is SWE-chat, pinned in `config/corpora.yaml` to the
revision analysed in the paper. Only the six parquet tables are fetched; the
raw per-session transcripts are redundant with `conversations.parquet` and
are skipped. `03` writes the provenance record the paper's Method cites and
audits for unpinned revisions and unaccounted files.

### 3. Build the measures

```bash
python data_processing/01_canonicalize_actions.py     # tool calls -> six action types
python data_processing/02_extract_narrative_units.py  # plan units and claim units
python data_processing/03_align_and_score.py          # divergence, omission, probe
python data_processing/04_build_analysis_dataset.py   # sessions.csv and claims.csv
```

Steps 2 and 3 call a language model. Calls are cached on disk by snapshot,
prompt and parameters, so re-running is free and returns identical output.
Step 2 runs a one-call preflight before each batch.

A full run at the pinned snapshot costs approximately 70 USD.

### 4. Analyse

```bash
python analysis/rq2_self_report_fidelity/run_rq2.py       # paper §6.1
python analysis/rq3_narrative_repair/run_rq3.py           # paper §6.2
python analysis/rq1_plan_execution_divergence/run_rq1.py  # paper §6.2.1
python validation/01_validate_extractors.py               # paper §5
```

Or `make all`.

---

## Validation

Two measurement steps use a language model, and both were hand-validated.
The results are in `validation/outputs/`.

**Plan extraction** was scored against the prose the extractor read.
`validation/code_plans.py` draws a sample of prospective spans, shows the
agent's own text beside the units extracted from it, and records which units
are not stated and whether any stated intention was missed. Reported in the
paper: precision 0.807, span completeness 0.820, F1 0.814, against a
threshold of 0.75 set before validation.

**Claim adjudication** was scored against a blind binary hand coding.
`validation/code_claims.py` presents one claim at a time with its session's
action log and hides the model's verdict. Reported in the paper: Cohen's
kappa 0.185, with the model judging 67% of sampled claims supported where
hand coding judged 36%. The paper reports the commission rate this produces
descriptively and draws no inference from it.

To repeat either validation:

```bash
python validation/01_validate_extractors.py    # draws the claim sheet
python validation/code_claims.py               # binary hand coding
python validation/code_plans.py --n 50         # plan extraction hand coding
python validation/code_plans.py --score
python validation/01_validate_extractors.py --score-sheet
```

---

## Repository layout

```
config/            run configuration and the corpus registry, both hashed
                   into every result file
src/               shared library, imported and never run as a pipeline step
prompts/           the four extraction prompts, verbatim as used
setup/             environment and data-access checks
data_collection/   corpus fetching and the provenance manifest
data_processing/   canonicalisation, extraction, alignment, analysis tables
validation/        measurement validation and the hand-coding tools
analysis/          one directory per measure, each with its own outputs
tests/             pytest suite and schema-matched fixtures
data/, logs/       gitignored
```

Each script runs standalone and writes tidy CSV, a JSON result object, a
plain-text APA report, and figures in PNG and PDF. Output directories are
created on demand.

Every JSON result records the git commit, configuration hash, random seed,
corpus revisions and model snapshot that produced it. The seed is fixed at
20260910.

---

## Tests

```bash
make test        # 80 tests
```

Covers path resolution, configuration validation, the logging and IO
conventions, and the reporting rules, including that a result cannot be added
to a report without an effect size. Fixtures in `tests/fixtures/` match the
corpus schema, so the pipeline is testable without downloading the corpus.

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
ruled out after inspection: the SWE-bench experiments repository no longer
ships reasoning traces, and GUI-Odyssey records action types and coordinates
without agent prose.

## Licence

MIT for the code. Each corpus keeps its own licence.
