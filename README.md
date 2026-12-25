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

## Design decisions

**Bad data stops the pipeline at startup.** Columns, types, missing values and category format are
checked once, on load. No value is guessed and no row is dropped; the only tidying is trimming
spaces around text and removing the time of day from dates. A wrong total is worse than a failed start. The checks are plain pandas; a schema library such as
Pandera would be more than one six-column table needs.

**One place turns periods into dates** (`periods.py`). As the spec defines them, "last month" leaves
out the current month (November 2025) while "last 3 months" includes it (October to December 2025).
Month counts and named periods go through the same code, so `months=6` and `last_6_months` always
agree.

**"Today" is the latest date in the whole dataset**, not each user's own last transaction.

**Refunds and cashback count as income**, following the spec's "negative is money in". The
trade-off is that spending on returned items looks slightly high.
