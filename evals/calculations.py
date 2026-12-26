"""Ask questions that need a calculation nobody prepared, and compare with the right answers.

uv run python -m evals.calculations    # costs about two cents

The right answers were worked out from the workbook with separate code.
"""

import re
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd

from vola_pipeline.config import Settings
from vola_pipeline.data import load_transactions
from vola_pipeline.pipeline import TransactionRAGPipeline

MODELS = ("openai/gpt-6-luna", "anthropic/claude-haiku-5.5")
JOSE, SARAH = "usr_a1b2c3d4", "usr_e5f6g7h8"
# User, question, and what the answer has to contain (a pattern).
CASES = [
    (JOSE, "What was my average coffee purchase?", r"\$7\b"),
    (JOSE, "What is my median purchase?", r"\$80\b"),
    (JOSE, "How much did I spend between November 10 and November 20?", r"\$207\b"),
    (JOSE, "How many purchases over $500 did I make?", r"\b8\b|\beight\b"),
    (JOSE, "How much do I spend on weekends compared to weekdays?", r"\$5,322"),
    (JOSE, "How much did I spend on food and travel together in the last 6 months?", r"\$876\b"),
    (JOSE, "If I cut my travel spending by 20%, how much would I save?", r"\$383\.60|\$384\b"),
    (JOSE, "At this rate, how long until I save $10,000?", r"\b(4|four)\b[\w ]* months"),
    (SARAH, "At the pace of the last 3 months, what do I spend in a year?", r"\$54,68[78]"),
    (SARAH, "By what percentage did my spending rise from October to December?", r"14\.5"),
    (SARAH, "What is my average spending per day in December?", r"\$179\.58|\$180\b"),
    (SARAH, "Which day of the week do I spend the most on?", r"Tuesday"),
    (SARAH, "With half the housing costs in September, what was my net?", r"\$1,12[12]"),
    (SARAH, "How much must I put aside each month to save $5,000 in 10 months?", r"\$500\b"),
]  # fmt: skip


def main() -> None:
    transactions = load_transactions(Path("assessment_transaction_data.xlsx"))
    for model in MODELS:
        with ThreadPoolExecutor(7) as pool:
            results = list(pool.map(partial(ask, transactions, model), CASES))
        wrong = [
            f"    {question}\n        {result['response'][:300]!r} {result['guardrail_flags']}"
            for (_, question, expected), result in zip(CASES, results, strict=True)
            if not re.search(expected, result["response"])
        ]
        print(f"{model}: {len(CASES) - len(wrong)} of {len(CASES)} right")
        print(*wrong, sep="\n", end="\n" if wrong else "")


def ask(transactions: pd.DataFrame, model: str, case: tuple[str, str, str]) -> dict[str, Any]:
    user_id, question, _ = case
    # A pipeline for each question, so that they don't become each other's history.
    with tempfile.TemporaryDirectory() as folder:
        settings = Settings(openrouter_models=(model,), output_dir=Path(folder))
        return TransactionRAGPipeline(transactions, settings=settings).run(user_id, question)


if __name__ == "__main__":
    main()
