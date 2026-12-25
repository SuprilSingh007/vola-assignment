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

**The model asks for calculations; it never writes them** (`operations.py`). It fills in one small
JSON query (filter, group, aggregate, sort, top n), which is validated before anything runs. One
general query covers more questions than a set of narrow tools, and is safer than running pandas or
SQL written by a model. The query has no user field, and the engine refuses rows from more than one
user.

**Results carry their own evidence.** Each result holds the numbers, the exact dates and the filters
used. The same object goes to the model, to `data_summary` and to the hallucination check. Shares
and averages are calculated here so that the model doesn't have to do arithmetic.

**Empty results explain themselves.** They say why nothing was found (before your data starts, no
such category, income rather than spending) and name the nearest month that has matching data.

**Merchant names match loosely**, so "trader joes" finds "Trader Joe's" and "amazon" also finds
"Amazon Refund". The result lists the merchants it matched, so a match that is too wide is visible.
