.PHONY: install check test lint tune train golden serve serve-node docker

install:        ## Python environment from the lock file (needs uv)
	uv sync
check: lint test
lint:
	uv run ruff check .
	uv run ruff format --check .
test:
	uv run pytest
	npm test
tune:           ## search parameters, about 15 minutes
	uv run python -m valuation.training --tune
train:          ## evaluate, check quality gates, export models/, refresh golden.json and the README chart
	uv run python -m valuation.training
	uv run python -m tests.make_golden
	uv run python docs/make_chart.py
golden:
	uv run python -m tests.make_golden
serve:          ## Python service on http://127.0.0.1:8000
	uv run uvicorn valuation.server:app --reload
serve-node:     ## the Vercel functions on http://127.0.0.1:3000
	npm run dev
docker:
	docker build -t property-valuation .
