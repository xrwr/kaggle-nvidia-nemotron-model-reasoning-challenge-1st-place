HOST ?= 127.0.0.1
PORT ?= 8000
SFT_ARGS ?=
EVAL_ARGS ?= experiment=003_nemotron

.PHONY: sync sync-vllm sync-all test viewer viewer-prod train-sft eval-rule-solvers eval-model

sync:
	uv sync

sync-vllm: sync

sync-all: sync

test:
	uv run pytest tests/test_solver.py tests/test_viewer_data.py tests/test_evaluation_viewer_app.py tests/test_eval_metric.py tests/test_rule_solver_eval.py tests/test_generic_eval.py tests/test_makefile.py -v

viewer:
	uv run uvicorn app.evaluation_viewer:app --reload --host $(HOST) --port $(PORT)

viewer-prod:
	uv run uvicorn app.evaluation_viewer:app --host $(HOST) --port $(PORT)

train-sft:
	uv run python scripts/train_sft.py $(SFT_ARGS)

eval-rule-solvers:
	uv run python scripts/evaluate_rule_solvers.py

eval-model:
	uv run python scripts/evaluate_model.py $(EVAL_ARGS)
