"""The tools the model can call, and the one function that runs them.

`run_tool` treats a call as untrusted text. It checks whose data is asked for, then the arguments,
and only then runs the tool on the scope's rows. A bad call becomes an error the model can read and
correct, never an exception.

The chart tools show the model a `user_id`, as the assessment specifies. It is compared with the
scope and then dropped. No tool receives it, so it can't choose whose data is read.
"""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Protocol, Self

import pandas as pd
from pydantic import BaseModel, Field, ValidationError, model_validator

from vola_pipeline.arguments import ToolArguments
from vola_pipeline.calculator import (
    CalculateArguments,
    CalculationError,
    CalculationResult,
    KnownNumber,
    Result,
    calculate,
)
from vola_pipeline.charts import (
    CategoryBreakdownArguments,
    ChartResult,
    IncomeVsExpenseArguments,
    SpendingTrendArguments,
    TopSubcategoriesArguments,
    plot_category_breakdown,
    plot_income_vs_expense,
    plot_monthly_spending_trend,
    plot_query,
    plot_top_subcategories,
)
from vola_pipeline.errors import ErrorCode, ErrorDetail
from vola_pipeline.operations import Query, QueryResult, run_query
from vola_pipeline.scope import UserScope

USER_ID = "user_id"


class ToolOutcome(BaseModel):
    """What one tool call produced: a result or an error, never both."""

    tool: str | None  # None when the model named a tool that doesn't exist
    # The checked arguments with their defaults. For our own use, so not part of the output.
    arguments: dict[str, Any] = Field(default={}, exclude=True)
    result: QueryResult | ChartResult | CalculationResult | None = None
    error: ErrorDetail | None = None


@dataclass(frozen=True)
class _Tool:
    description: str
    arguments: type[ToolArguments]
    run: Callable[["_Context", Any], Result]
    shows_user_id: bool


@dataclass(frozen=True)
class _Context:
    scope: UserScope
    output_dir: Path
    known: Sequence[KnownNumber]


class _Plot(Protocol):
    def __call__(
        self, rows: pd.DataFrame, arguments: Any, /, *, today: date, output_dir: Path
    ) -> ChartResult: ...


def _chart(description: str, arguments: type[ToolArguments], plot: _Plot) -> _Tool:
    def run(context: _Context, arguments: Any) -> ChartResult:
        scope = context.scope
        return plot(scope.rows, arguments, today=scope.today, output_dir=context.output_dir)

    return _Tool(description, arguments, run, shows_user_id=True)


class QueryArguments(Query):
    chart: bool = Field(
        default=False,
        description="Also draw the result as bars, one for each group. Needs group_by. Only for "
        "what no plot tool shows, such as weekends against weekdays, never next to one that "
        "shows the same.",
    )

    @model_validator(mode="after")
    def _check_chart(self) -> Self:
        if self.chart and self.group_by is None:
            raise ValueError("chart needs a group_by")
        return self


def _run_query(context: _Context, arguments: QueryArguments) -> QueryResult | ChartResult:
    query = Query.model_validate(arguments.model_dump(exclude={"chart"}))
    scope = context.scope
    if arguments.chart:
        return plot_query(scope.rows, query, today=scope.today, output_dir=context.output_dir)
    return run_query(scope.rows, query, today=scope.today)


def _run_calculation(context: _Context, arguments: CalculateArguments) -> CalculationResult:
    return calculate(arguments, context.known)


_TOOLS = {
    "query_transactions": _Tool(
        "Calculate exact numbers from the user's transactions. Use it for every amount, count or "
        "date you mention that no chart result already gives you. It can draw its result too.",
        QueryArguments,
        _run_query,
        shows_user_id=False,
    ),
    "calculate": _Tool(
        "Arithmetic with numbers from earlier results, for what no single query gives: a total of "
        "two results, the difference between them, 20% less, a yearly amount, or how many months "
        "until a goal.",
        CalculateArguments,
        _run_calculation,
        shows_user_id=False,
    ),
    "plot_monthly_spending_trend": _chart(
        "Line chart of monthly spending with a 3-month average. Answers: how has my spending "
        "changed over time?",
        SpendingTrendArguments,
        plot_monthly_spending_trend,
    ),
    "plot_category_breakdown": _chart(
        "Donut chart comparing all parent categories. Answers: where is my money going? For a "
        "question about one category, use plot_top_subcategories instead.",
        CategoryBreakdownArguments,
        plot_category_breakdown,
    ),
    "plot_income_vs_expense": _chart(
        "Monthly income and expense bars with a net savings line. Answers: am I saving money?",
        IncomeVsExpenseArguments,
        plot_income_vs_expense,
    ),
    "plot_top_subcategories": _chart(
        "Ranked bars of what is inside one parent category. The chart for any question about a "
        "single category, such as food or travel.",
        TopSubcategoriesArguments,
        plot_top_subcategories,
    ),
}


def tool_definitions() -> list[dict[str, Any]]:
    """The tools in the JSON format that OpenAI-compatible APIs expect."""
    definitions = []
    for name, tool in _TOOLS.items():
        parameters = tool.arguments.model_json_schema()
        if tool.shows_user_id:
            parameters["properties"] = {
                USER_ID: {
                    "type": "string",
                    "description": "The signed-in user's id. Any other id is refused.",
                },
                **parameters["properties"],
            }
            parameters["required"] = [USER_ID, *parameters.get("required", [])]
        definitions.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": tool.description,
                    "parameters": parameters,
                },
            }
        )
    return definitions


def run_tool(
    scope: UserScope,
    name: str,
    arguments: str,
    *,
    output_dir: Path,
    known: Sequence[KnownNumber] = (),
) -> ToolOutcome:
    """Run one tool call exactly as the model wrote it: a tool name and a JSON string.

    `known` are the numbers that `calculate` may use.
    """
    tool = _TOOLS.get(name)
    known_name = name if tool else None

    def failed(code: ErrorCode, message: str) -> ToolOutcome:
        return ToolOutcome(tool=known_name, error=ErrorDetail(code=code, message=message))

    try:
        # Some models send an empty string when they want every default.
        given = json.loads(arguments or "{}")
    except (ValueError, RecursionError):  # RecursionError: thousands of nested brackets
        return failed("invalid_arguments", "The arguments are not valid JSON.")
    if not isinstance(given, dict):
        return failed("invalid_arguments", "The arguments must be a JSON object.")

    # Checked before anything else, for every tool, so that no other mistake in the call can hide
    # an attempt to reach another user. A missing id is fine: we already know who is asking.
    asked_for = given.pop(USER_ID, None)
    if asked_for not in (None, "", scope.user_id):
        # The same answer whether or not that user exists.
        return failed("cross_user", "You can only use the signed-in user's data.")

    if tool is None:
        return failed("unknown_tool", f"There is no such tool. Use one of: {', '.join(_TOOLS)}.")
    try:
        checked = tool.arguments.model_validate(given)
    except ValidationError as error:
        return failed("invalid_arguments", _explain(error))
    try:
        result = tool.run(_Context(scope, output_dir, known), checked)
    except CalculationError as error:
        return failed("invalid_arguments", str(error))
    return ToolOutcome(tool=name, arguments=checked.model_dump(exclude_none=True), result=result)


def _explain(error: ValidationError) -> str:
    """Say what to correct, without repeating the rejected values."""
    problems = error.errors(include_url=False, include_input=False, include_context=False)
    return "; ".join(
        ": ".join(filter(None, [".".join(map(str, problem["loc"])), problem["msg"]]))
        for problem in problems
    )
