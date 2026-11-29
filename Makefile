# AgentRubric — common commands
# Run: make help  to see all available commands
# Requires: GNU make (pre-installed on Mac/Linux, install via chocolatey on Windows)
#
# All paths come from agentrubric/paths.py. Committed inputs live in
# agentrubric/data/; everything generated goes to outputs/ (git-ignored),
# or to $AGENTRUBRIC_OUTPUTS_DIR if set.

PY ?= python
SMALL  = agentrubric/data/sample_responses_small.json
FULL   = agentrubric/data/sample_responses.json

.PHONY: help run verbose quiet export pairs splits train train-smoke eval eval-mock cv report verify test test-integration clean

help:
	@echo ""
	@echo "  AgentRubric — available commands"
	@echo ""
	@echo "  Pipeline (needs GROQ_API_KEY in .env):"
	@echo "    make run        3-sample pipeline run (quick check)"
	@echo "    make verbose    3-sample run with DEBUG output"
	@echo "    make quiet      3-sample run, warnings/errors only"
	@echo "    make export     Full 40-sample run, fresh DB, export preference pairs"
	@echo ""
	@echo "  Training / evaluation:"
	@echo "    make splits     Split exported pairs into train/eval (+ manifest)"
	@echo "    make train      Train the reward model (LoRA, fp32; GPU recommended)"
	@echo "    make train-smoke  10-step trainer plumbing check (not a result)"
	@echo "    make eval       Pairwise accuracy on held-out pairs + benchmark"
	@echo "    make eval-mock  Same, with a fake scorer (plumbing check, no model)"
	@echo "    make cv         5-fold cross-validated accuracy on the exported pairs"
	@echo "    make report     HTML report from training + eval outputs"
	@echo ""
	@echo "  Development:"
	@echo "    make test              Run tests (no API key or network needed)"
	@echo "    make test-integration  Run tests that make real Groq calls"
	@echo "    make verify            Run code quality checks"
	@echo "    make clean             Remove caches and generated outputs/"
	@echo ""

run:
	$(PY) -m agentrubric.run_pipeline --data $(SMALL) --sleep 5

verbose:
	$(PY) -m agentrubric.run_pipeline --data $(SMALL) --sleep 5 --verbose

quiet:
	$(PY) -m agentrubric.run_pipeline --data $(SMALL) --sleep 5 --quiet

export:
	$(PY) -m agentrubric.run_pipeline --data $(FULL) --reset-db --export-pairs

splits:
	$(PY) -m agentrubric.training.dataset_prep

train:
	$(PY) -m agentrubric.training.reward_trainer

train-smoke:
	$(PY) -m agentrubric.training.reward_trainer --quick-test

eval:
	$(PY) -m agentrubric.experiments.run_experiment

eval-mock:
	$(PY) -m agentrubric.experiments.run_experiment --mock

cv:
	$(PY) -m agentrubric.experiments.cross_validate --name main --folds 5

report:
	$(PY) -m agentrubric.dashboard.visualize

verify:
	$(PY) scripts/verify.py

test:
	$(PY) -m pytest agentrubric/tests/ -v --tb=short -m "not integration"

test-integration:
	$(PY) -m pytest agentrubric/tests/ -v --tb=short -m "integration"

clean:
	@find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null; true
	@find . -name "*.pyc" -delete 2>/dev/null; true
	@rm -rf outputs
	@echo "Cleaned (removed outputs/)."
