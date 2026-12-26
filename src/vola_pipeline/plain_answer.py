"""Answers written by code from calculated results, for when no language model can write one."""

from vola_pipeline.charts import ChartResult
from vola_pipeline.operations import Query, QueryResult, run_query
from vola_pipeline.periods import DateRange
from vola_pipeline.scope import UserScope
from vola_pipeline.tools import ToolOutcome


def key_figures(scope: UserScope) -> list[ToolOutcome]:
    """The figures to show when we don't have results that belong to the question."""
    queries = [
        Query(metric="spending", period="last_month", group_by="parent_category", top_n=3),
        Query(metric="income", period="last_6_months"),
        Query(metric="spending", period="last_6_months"),
        Query(metric="net", period="last_6_months"),
    ]
    return [
        ToolOutcome(
            tool="query_transactions", result=run_query(scope.rows, query, today=scope.today)
        )
        for query in queries
    ]


def describe(outcomes: list[ToolOutcome]) -> str:
    """One or two sentences for each result, and nothing for errors."""
    sentences: list[str] = []
    for outcome in outcomes:
        if isinstance(outcome.result, QueryResult):
            sentences.append(_describe(outcome.result))
        elif isinstance(outcome.result, ChartResult):
            sentences += [_describe(result) for result in outcome.result.data.values()]
    # Two tools can return the same numbers. Say them once.
    return " ".join(sentence for sentence in dict.fromkeys(sentences) if sentence)


def _describe(result: QueryResult) -> str:
    if result.empty:
        return result.empty.message
    if result.covered is None or result.overall is None:
        return ""
    query = result.query
    metric: str = "net savings" if query.metric == "net" else query.metric
    if query.parent_category:
        metric = f"{_words(query.parent_category)} {metric}"
    dates = _dates(result.covered)
    if query.aggregate == "count":
        return f"You had {result.overall} transactions for {metric} {dates}."

    measure = {"average": "average ", "monthly_average": "average monthly "}.get(
        query.aggregate, ""
    )
    text = f"Your {measure}{metric} {dates} came to {_dollars(result.overall)}."
    if result.rows and query.group_by != "month" and query.sort in (None, "largest_first"):
        top = result.rows[0]
        name = top.group if query.group_by == "merchant" else _words(top.group)
        text += f" The largest part was {name} at {_dollars(top.value)}."
    return text


def _words(code: str) -> str:
    return code.replace("_", " ").lower()


def _dates(period: DateRange) -> str:
    return f"from {period.start:%Y-%m-%d} to {period.end:%Y-%m-%d}"


def _dollars(amount: float) -> str:
    return f"{'-' if amount < 0 else ''}${abs(amount):,.0f}"
