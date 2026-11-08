# Prompts

One file per extraction step, versioned with the code. Every prompt is hashed
into the run manifest, so a report always records which prompt text produced it.

| File | Used by | Produces |
|---|---|---|
| `plan_extraction.txt` | `data_processing/02` | prospective plan units |
| `claim_extraction.txt` | `data_processing/02` | retrospective claim units |
| `alignment_adjudication.txt` | `data_processing/03` | claim-to-action verdicts |
| `reconstruction_probe.txt` | `data_processing/03` | blind action-log rebuild |
| `claim_coverage_matcher.txt` | `analysis/model_jobs` | one-to-many claim coverage (J1) |
| `oversight_probe.txt` | `analysis/model_jobs` | answers to the oversight questions (J2) |
| `log_only_report.txt` | `analysis/model_jobs` | synthetic report from the log (J3a) |
| `log_and_task_report.txt` | `analysis/model_jobs` | synthetic report from the log and first message (J3b) |

Each file has a `SYSTEM` block and a `USER` block separated by a line reading
`USER`. Placeholders in braces (`{PROSE}`, `{CLAIM}`, `{CLAIMS}`, `{ACTIONS}`, `{REPORT}`, `{FIRST_USER}`)
are substituted at call time.

**Changing a prompt invalidates the cache and the reliability figures.** If you
edit one after extraction has run, bump the filename to `_v2` and re-run
`validation/01_validate_extractors.py`.
