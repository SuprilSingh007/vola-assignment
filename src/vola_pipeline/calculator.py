"""Arithmetic on numbers that are already known, for questions that no single query answers.

"If I cut travel by 20%, how much would I save?" needs one query and one calculation. The model
chooses the operation and the numbers, and this code does the arithmetic. It only accepts numbers
that it can trace to a tool result, the profile or the user's own question, so the model can't slip
in one that it made up. The result names those sources, so that a mix-up of two months is visible.
"""

import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import reduce
from operator import mul
from typing import Annotated, Literal, Self

from pydantic import BaseModel, Field, model_validator

from vola_pipeline.arguments import ToolArguments
from vola_pipeline.charts import ChartResult
from vola_pipeline.operations import QueryResult
from vola_pipeline.periods import in_words
from vola_pipeline.profile import UserProfile

type Operation = Literal[
    "add", "subtract", "multiply", "divide", "percent_of", "share_percent", "change_percent"
]
PERCENTAGES: set[Operation] = {"share_percent", "change_percent"}
MAX_VALUES = 12
CONSTANTS = {7: "days in a week", 12: "months in a year", 52: "weeks in a year", 365: "days a year"}
# From this size on, a number without its cents still can't be mistaken for another one.
ROUNDED_FROM = 100


class CalculateArguments(ToolArguments):
    operation: Operation = Field(
        description=(
            "add and multiply: all values. subtract: first minus second. divide: first by second. "
            "percent_of: first percent of second (20, 1918 is 20% of 1918). share_percent: first "
            "as a percentage of second. change_percent: from first to second."
        )
    )
    values: Annotated[
        list[Annotated[float, Field(allow_inf_nan=False)]],
        Field(min_length=2, max_length=MAX_VALUES),
    ] = Field(
        description=(
            "Numbers copied from earlier tool results or the user's question. Call the other tools "
            "first; a number that isn't in a result yet is refused."
        )
    )

    @model_validator(mode="after")
    def _check_number_of_values(self) -> Self:
        if self.operation not in ("add", "multiply") and len(self.values) != 2:
            raise ValueError(f"{self.operation} needs exactly 2 values")
        return self


class CalculationInput(BaseModel):
    value: float
    source: str


class CalculationResult(BaseModel):
    operation: Operation
    inputs: list[CalculationInput]
    value: float
    # For "how many months until": 3.8 months of saving means waiting 4.
    rounded_up: int | None = None


class CalculationError(Exception):
    """The message is safe to show to the model."""


@dataclass(frozen=True)
class KnownNumber:
    value: float
    source: str


def calculate(arguments: CalculateArguments, known: Iterable[KnownNumber]) -> CalculationResult:
    known = [*known, *(KnownNumber(value, name) for value, name in CONSTANTS.items())]
    inputs = [_trace(value, known) for value in arguments.values]
    first, second = inputs[0].value, inputs[1].value
    if second == 0 and arguments.operation == "divide":
        raise CalculationError("Can't divide by zero.")
    if (second if arguments.operation == "share_percent" else first) == 0 and (
        arguments.operation in PERCENTAGES
    ):
        raise CalculationError("There is no percentage of zero.")

    match arguments.operation:
        case "add":
            value = math.fsum(each.value for each in inputs)
        case "multiply":
            value = reduce(mul, (each.value for each in inputs))
        case "subtract":
            value = first - second
        case "divide":
            value = first / second
        case "percent_of":
            value = first * second / 100
        case "share_percent":
            value = 100 * first / second
        case "change_percent":
            value = 100 * (second - first) / abs(first)
    if not math.isfinite(value):
        raise CalculationError("The result is too large.")
    return CalculationResult(
        operation=arguments.operation,
        inputs=inputs,
        value=round(value, 1 if arguments.operation in PERCENTAGES else 2),
        rounded_up=math.ceil(value) if arguments.operation == "divide" else None,
    )


def _trace(value: float, known: list[KnownNumber]) -> CalculationInput:
    """Find where a number comes from. A net of -881 is also "881 short", so signs don't matter."""
    matches = [each for each in known if math.isclose(abs(each.value), abs(value), abs_tol=0.005)]
    if not matches and value.is_integer() and abs(value) >= ROUNDED_FROM:
        matches = [each for each in known if abs(abs(each.value) - abs(value)) <= 0.5]
    if not matches:
        raise CalculationError(
            f"{value:g} is not in any tool result yet, nor in the question. Get it from "
            "query_transactions first, or copy it exactly."
        )
    # Several results can hold the same number. Two sources are enough to notice a mix-up.
    sources = list(dict.fromkeys(each.source for each in matches))[:2]
    exact = abs(matches[0].value)
    return CalculationInput(value=-exact if value < 0 else exact, source=" or ".join(sources))


type Result = QueryResult | ChartResult | CalculationResult


def known_numbers(
    results: Iterable[Result], profile: UserProfile, asked: Iterable[float]
) -> list[KnownNumber]:
    """Every number that a calculation may use. `asked` are those in the user's question."""
    known: list[KnownNumber] = []
    for result in results:
        if isinstance(result, QueryResult):
            known += _from_query(result)
        elif isinstance(result, ChartResult):
            known += [each for part in result.data.values() for each in _from_query(part)]
            known += [KnownNumber(value, name) for name, value in result.derived.items()]
        else:
            known.append(KnownNumber(result.value, "an earlier calculation"))
            if result.rounded_up is not None:
                known.append(KnownNumber(result.rounded_up, "an earlier calculation, rounded up"))
    known.append(KnownNumber(profile.transaction_count, "all transactions"))
    if profile.average_monthly_spending is not None:
        known.append(KnownNumber(profile.average_monthly_spending, "average monthly spending"))
    known += [
        KnownNumber(row.value, f"{row.group} spending over all months")
        for row in profile.top_categories
    ]
    return known + [KnownNumber(value, "the user's question") for value in asked]


def _from_query(result: QueryResult) -> Iterator[KnownNumber]:
    if result.covered is None:
        return
    query, period = result.query, in_words(result.covered, exact=result.query.has_exact_days)
    about = " ".join([*query.categories, *([query.merchant] if query.merchant else [])])
    what = f"{about} {query.metric}".strip()
    measure = "" if query.aggregate == "total" else f"{query.aggregate.replace('_', ' ')} of "
    if result.overall is not None:
        yield KnownNumber(result.overall, f"{measure}{what}, {period}")
    for row in result.rows:
        yield KnownNumber(row.value, f"{measure}{what}, {row.group}")
        if row.share_percent is not None:
            yield KnownNumber(row.share_percent, f"share of {what}, {row.group}")
        if row.change_from_previous_month is not None:
            yield KnownNumber(row.change_from_previous_month, f"change in {what}, {row.group}")
    if result.monthly_average is not None:
        yield KnownNumber(result.monthly_average, f"monthly average of {what}, {period}")
    if result.percent_of_income is not None:
        yield KnownNumber(result.percent_of_income, f"{what} as a share of income, {period}")
    yield KnownNumber(result.transaction_count, f"number of {what} transactions, {period}")
    yield KnownNumber(result.months_covered, f"months in {period}")
    yield KnownNumber(result.days_covered, f"days in {period}")
