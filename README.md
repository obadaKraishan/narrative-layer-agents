# Plans They Abandon, Reports They Author

Analysis code for the CHI 2027 paper *Plans They Abandon, Reports They
Author: The Narrative Layer of Autonomous Agents*.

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
python data_processing/01_canonicalize_actions.py     # tool calls -> fine types, episodes
python data_processing/02_extract_narrative_units.py  # plan units and claim units
python data_processing/03_align_and_score.py          # divergence, omission, probe
python data_processing/04_build_analysis_dataset.py   # sessions.csv and claims.csv
```

Step 2 reads its model outputs from the disk cache by snapshot, prompt and
parameters, and stops if a prompt is uncached unless `--allow-spend --max-usd N`
is given. `--dry-run` counts uncached calls and estimates their cost. Step 3 uses
the cached adjudicator verdicts; `--legacy` runs the original path.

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

`validation/CODEBOOK.md` holds the coding rules. `validation/02_build_coding_tools.py`
draws the samples and writes one self-contained HTML file per task and coder.
`validation/03_score_human_coding.py` scores the exported CSV files.
`validation/code_plans.py` covers plan extraction, including `--recount` for
unit-level recall. `validation/01_validate_extractors.py --kappa-check` recomputes
the adjudicator kappa interval from the published matrix.

Plan extraction reports unit precision and span completeness separately.

```bash
python validation/01_validate_extractors.py --kappa-check
python validation/code_plans.py --recount
python validation/02_build_coding_tools.py
python validation/03_score_human_coding.py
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
analysis/          one directory per measure, plus robustness/ and model_jobs/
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
make test
```

Covers path resolution, configuration validation, the logging and IO conventions,
the reporting rules, the exact LCS, the action taxonomy, the matchers, the measures,
and an end-to-end rehearsal of every script on a synthetic corpus with seeded model
outputs. Fixtures in `tests/fixtures/` match the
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

## Citation

Obada Kraishan and Kulsawasd Jitkajornwanich. 2027. *Plans They Abandon,
Reports They Author: The Narrative Layer of Autonomous Agents.* In Proceedings
of the 2027 CHI Conference on Human Factors in Computing Systems (CHI '27).
ACM. https://doi.org/10.1145/3856830.3877039
