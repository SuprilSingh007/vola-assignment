# Vola transaction analysis pipeline

Takes a `user_id` and a plain-English question, and answers from that user's transactions with an
LLM-written analysis and charts. Work in progress.

## Setup

Requires [uv](https://docs.astral.sh/uv/). It installs Python 3.12 if you don't have it.

```bash
uv sync
cp .env.example .env   # then add your OpenRouter key, or set MOCK_LLM=1
```

## Checks

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy
```
