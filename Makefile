# Each target wraps a script that also runs standalone.

PYTHON ?= python
SEED   ?= 20260910

.PHONY: help install setup data process score validate rq1 rq2 rq3 robustness paper jobs-dry-run coding-tools all test clean check

help:
	@echo "narrative-layer-agents"
	@echo ""
	@echo "  make install    install pinned dependencies"
	@echo "  make setup      check environment and probe data access (downloads nothing)"
	@echo "  make data       fetch corpora and build the corpus manifest"
	@echo "  make process    canonicalize, extract, align, build analysis tables"
	@echo "  make validate   validate the extractor and the adjudicator, and score the hand codes"
	@echo "  make rq1        plan-execution divergence"
	@echo "  make rq2        self-report fidelity"
	@echo "  make rq3        narrative repair"
	@echo "  make robustness nulls, category and timing variants, scaffold strata, waterfall"
	@echo "  make jobs-dry-run  estimate the model jobs; calls nothing"
	@echo "  make score      score the cached model-job outputs; calls nothing"
	@echo "  make paper      tables, figures, supplement, numbers and the released results"
	@echo "  make coding-tools  draw samples and write the HTML coding tools"
	@echo "  make all        process -> score -> validate -> rq1 rq2 rq3 robustness -> paper"
	@echo "  make test       run the test suite"
	@echo "  make check      test + verify no data or secrets are staged"

install:
	$(PYTHON) -m pip install -r requirements.txt

setup:
	$(PYTHON) setup/01_check_environment.py
	$(PYTHON) setup/02_verify_data_access.py

data:
	$(PYTHON) data_collection/01_fetch_primary_corpora.py
	$(PYTHON) data_collection/02_fetch_replication_corpora.py
	$(PYTHON) data_collection/03_build_corpus_manifest.py

process:
	$(PYTHON) data_processing/01_canonicalize_actions.py
	$(PYTHON) data_processing/02_extract_narrative_units.py
	$(PYTHON) data_processing/03_align_and_score.py
	$(PYTHON) data_processing/04_build_analysis_dataset.py

validate:
	$(PYTHON) validation/01_validate_extractors.py --kappa-check
	$(PYTHON) validation/01_validate_extractors.py --score-sheet
	$(PYTHON) validation/03_score_human_coding.py

rq1:
	$(PYTHON) analysis/rq1_plan_execution_divergence/run_rq1.py --seed $(SEED)

rq2:
	$(PYTHON) analysis/rq2_self_report_fidelity/run_rq2.py --seed $(SEED)
	$(PYTHON) analysis/rq2_self_report_fidelity/abandoned_steps.py --seed $(SEED)

rq3:
	$(PYTHON) analysis/rq3_narrative_repair/run_rq3.py --seed $(SEED)

robustness:
	$(PYTHON) analysis/robustness/01_repair_nulls_and_categories.py --seed $(SEED)
	$(PYTHON) analysis/robustness/02_mapper_timing_source.py --seed $(SEED)
	$(PYTHON) analysis/robustness/03_scaffold_and_equivalence.py --seed $(SEED)
	$(PYTHON) analysis/robustness/04_waterfall.py --seed $(SEED)

score:
	$(PYTHON) analysis/model_jobs/score_jobs.py --seed $(SEED)
	$(PYTHON) analysis/model_jobs/score_jobs.py --test-audit

paper:
	$(PYTHON) analysis/paper/make_tables.py
	$(PYTHON) analysis/paper/make_figures.py
	$(PYTHON) analysis/paper/make_supplement.py
	$(PYTHON) analysis/paper/make_numbers.py
	$(PYTHON) analysis/paper/make_results.py

jobs-dry-run:
	$(PYTHON) analysis/model_jobs/run_jobs.py --job J1 --dry-run
	$(PYTHON) analysis/model_jobs/run_jobs.py --job J2 --dry-run
	$(PYTHON) analysis/model_jobs/run_jobs.py --job J3 --dry-run

coding-tools:
	$(PYTHON) validation/02_build_coding_tools.py

all: process score validate rq1 rq2 rq3 robustness paper

test:
	$(PYTHON) -m pytest tests/ -q

# refuse to proceed if data or secrets are staged
check: test
	@echo "checking for staged data or secrets..."
	@! git status --porcelain | grep -E '^\s*A?\s*(data/|\.env$$)' || (echo "REFUSING: data or .env is staged" && exit 1)
	@! git log -p --all 2>/dev/null | grep -iE 'api[_-]key\s*=\s*[A-Za-z0-9_-]{12,}' || (echo "REFUSING: a key-shaped string is in history" && exit 1)
	@echo "clean."

clean:
	rm -rf __pycache__ .pytest_cache
	find . -name '*.pyc' -delete
	find . -name '*.tmp-write' -delete
	@echo "caches cleared. data/ and logs/ are untouched; remove those by hand."
