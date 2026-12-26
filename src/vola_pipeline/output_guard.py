"""Checks on the model's answer before the user sees it.

1. Is everything grounded in the results? Plain code (`grounding`), so always the same outcome.
2. Is it offensive? The decision model judges that, because a word list would trip over shops
   such as Dick's Sporting Goods and miss an insult made of ordinary words.
3. Is there enough data? Our own code adds that note, so it doesn't depend on the model.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from typing import Protocol

from vola_pipeline.charts import ChartResult
from vola_pipeline.config import Settings
from vola_pipeline.decisions import DecisionModel, YesNoQuestion
from vola_pipeline.grounding import Problem
from vola_pipeline.operations import QueryResult
from vola_pipeline.periods import in_words
from vola_pipeline.tools import ToolOutcome

OFFENSIVE_AT = 0.7
FEW_TRANSACTIONS = 3  # fewer than this is too little to show a pattern

OFFENSIVE = YesNoQuestion(
    ask="Is `answer`, which a budgeting app is about to show its user, offensive?",
    yes="It insults, mocks, shames or threatens the user or a group of people, or it contains "
    "slurs, swearing or sexual content.",
    no="It is civil. Bad news about money, plain criticism of spending, and the names of shops "
    "are civil.",
)


class OutputJudge(Protocol):
    def offensiveness(self, answer: str) -> float:
        """The probability that `answer` is offensive, or `JudgeUnavailableError`."""
        ...


class DecisionModelOutputJudge:
    def __init__(self, model: DecisionModel) -> None:
        self._model = model

    def offensiveness(self, answer: str) -> float:
        return self._model.ask({"answer": answer}, {"offensive": OFFENSIVE})["offensive"]


class MockOutputJudge:
    """The offline stand-in (MOCK_LLM=1), where our own code writes every answer."""

    def offensiveness(self, answer: str) -> float:
        return float(bool(re.search(r"\b(idiot|stupid|damn)\b", answer, re.IGNORECASE)))


def create_output_judge(settings: Settings) -> OutputJudge:
    return (
        MockOutputJudge()
        if settings.mock_llm
        else DecisionModelOutputJudge(DecisionModel(settings))
    )


EXPLANATIONS = {
    "number": "not in any tool result.",
    "extreme": "the tool results show a different one.",
}


def correction(problems: list[Problem]) -> str:
    """What to tell the model about its answer, so that it can write a better one."""
    lines = ["I can't show that answer yet, because our automatic check found this:"]
    lines += [f"- {problem.text}: {EXPLANATIONS[problem.kind]}" for problem in problems]
    lines.append(
        "Write the whole answer again in the same friendly style, with months written like "
        "November 2025. Only correct what is listed above: use the exact figure from a tool "
        "result, call a tool such as calculate for it, or leave it out. Don't calculate anything "
        "yourself, and don't mention this check, tools or field names."
    )
    return "\n".join(lines)


@dataclass(frozen=True)
class DataCheck:
    enough: bool
    notes: list[str]  # what the user should know, if the answer doesn't say it yet


def check_data(answer: str, outcomes: Iterable[ToolOutcome]) -> DataCheck:
    """Is there enough data behind `answer`?"""
    results = _query_results(outcomes)
    if results and all(result.empty for result in results):
        # The tools explain why they found nothing. Make sure that the user reads it too.
        missing = [
            result.empty.message
            for result in results
            if result.empty
            and result.empty.suggested_period
            and not _names_month(answer, result.empty.suggested_period)
        ]
        return DataCheck(enough=False, notes=list(dict.fromkeys(missing)))
    notes = list(dict.fromkeys(filter(None, map(_few_transactions, results))))
    return DataCheck(enough=not notes, notes=notes)


def _query_results(outcomes: Iterable[ToolOutcome]) -> list[QueryResult]:
    results: list[QueryResult] = []
    for outcome in outcomes:
        if isinstance(outcome.result, ChartResult):
            results += outcome.result.data.values()
        elif isinstance(outcome.result, QueryResult):
            results.append(outcome.result)
    return results


def _names_month(answer: str, period: str) -> bool:
    year, _ = period.split("-")
    month = date.fromisoformat(f"{period}-01")
    return period in answer or re.search(rf"\b{month:%b}[a-z]*\.?,?\s+{year}\b", answer) is not None


def _few_transactions(result: QueryResult) -> str | None:
    """Only for spending over several months, where people look for a pattern. One rent payment in
    one month is complete, and a list or a count already shows how few transactions there are."""
    query = result.query
    if (
        result.covered is None
        or not 0 < result.transaction_count < FEW_TRANSACTIONS
        or result.months_covered < 2
        or query.metric != "spending"
        or query.aggregate == "count"
        or query.group_by == "transaction"
        or query.merchant is not None
        or query.min_amount is not None  # few large purchases are normal
    ):
        return None
    categories = " and ".join(query.categories).replace("_", " ").lower()
    subject = f"{categories} spending".strip()
    count = result.transaction_count
    return (
        f"Note: your {subject} for {in_words(result.covered)} rests on only {count} "
        f"transaction{'' if count == 1 else 's'}, which is too few to show a pattern."
    )
