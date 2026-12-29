.PHONY: install lint test test-unit test-integration eval eval-adk playground serve infra-plan infra-apply deploy

install:
	uv sync --dev --extra lint --extra eval

lint:
	uv run --extra lint ruff check app tests
	uv run --extra lint ty check app
	uv run --extra lint codespell app tests README.md

test-unit:
	uv run pytest tests/unit -v

test-integration:
	uv run pytest tests/integration -v

test: test-unit

eval:
	agents-cli eval run --dataset tests/eval/datasets/trailpeak-dataset.json --config tests/eval/eval_config.yaml

eval-adk:
	uv run --extra eval pytest tests/eval/test_agent_eval.py -v

playground:
	agents-cli playground --otel-to-cloud

serve:
	uv run uvicorn app.fast_api_app:app --host 0.0.0.0 --port 8000 --reload

infra-plan:
	agents-cli infra single-project

infra-apply:
	agents-cli infra single-project --apply

deploy:
	agents-cli deploy --secrets "DB_PASS=trailpeak-refund-agent-db-password:latest"
