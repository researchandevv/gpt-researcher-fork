.PHONY: setup test lint all

all: lint test

setup:
	python -m pip install --upgrade pip
	pip install -e .
	pip install pytest pytest-asyncio pytest-timeout flake8

test:
	pytest tests/ --strict-markers --timeout=30 -q

lint:
	flake8 gpt_researcher/ --max-line-length=120 --count --show-source --statistics
