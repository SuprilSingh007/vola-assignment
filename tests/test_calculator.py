import json
from typing import Any

import pytest
from pydantic import ValidationError

from tests.helpers import JOSE, WORKBOOK
from vola_pipeline.calculator import (
    CalculateArguments,
    CalculationError,
    CalculationResult,
    KnownNumber,
    calculate,
    known_numbers,
)
from vola_pipeline.data import load_transactions
from vola_pipeline.operations import Query, QueryResult, run_query
from vola_pipeline.profile import build_profile
from vola_pipeline.scope import UserScope, open_scope

KNOWN = [
    KnownNumber(1918, "travel"),
    KnownNumber(42, "food"),
    KnownNumber(834.25, "flights"),
    KnownNumber(-881, "net"),
    KnownNumber(0, "nothing"),
    KnownNumber(20, "the user's question"),
    KnownNumber(10_000, "the user's question"),
    KnownNumber(2648.88, "monthly net"),
]


def run(operation: str, *values: float, known: list[KnownNumber] = KNOWN) -> CalculationResult:
    arguments = CalculateArguments.model_validate({"operation": operation, "values": values})
    return calculate(arguments, known)


@pytest.mark.parametrize(
    ("operation", "values", "expected"),
    [
        ("add", (1918, 42), 1960),
        ("add", (1918, 42, 834.25), 2794.25),
        ("subtract", (42, 1918), -1876),
        ("multiply", (2648.88, 12), 31786.56),
        ("divide", (1918, 42), 45.67),
        ("percent_of", (20, 1918), 383.6),
        ("share_percent", (42, 1918), 2.2),
        ("change_percent", (1918, 42), -97.8),
        ("change_percent", (42, 1918), 4466.7),
        ("change_percent", (-881, 42), 104.8),  # from a loss to a gain is a rise
        ("add", (1918, -881), 1037),
    ],
)
def test_each_operation(operation: str, values: tuple[float, ...], expected: float) -> None:
    assert run(operation, *values).value == expected


def test_a_goal_needs_whole_months() -> None:
    result = run("divide", 10_000, 2648.88)

    assert (result.value, result.rounded_up) == (3.78, 4)
    assert run("add", 42, 20).rounded_up is None


def test_the_result_names_where_its_numbers_come_from() -> None:
    result = run("percent_of", 20, 1918)

    assert [each.source for each in result.inputs] == ["the user's question", "travel"]


@pytest.mark.parametrize("value", [1919, 1917.4, 41, 43, 9_999, 0.5])
def test_a_number_from_nowhere_is_refused(value: float) -> None:
    with pytest.raises(CalculationError, match="not in any tool result"):
        run("add", 1918, value)


def test_a_large_number_without_its_cents_means_the_exact_one() -> None:
    assert run("multiply", 2649, 12).value == 31786.56

    with pytest.raises(CalculationError):  # 42.4 and 42 could be two different numbers
        run("add", 42, 1918, known=[KnownNumber(42.4, "a"), KnownNumber(1918, "b")])


def test_two_sources_are_named_when_the_number_is_in_both() -> None:
    known = [KnownNumber(5, "a"), KnownNumber(5, "a"), KnownNumber(5, "b"), KnownNumber(5, "c")]

    assert run("add", 5, 5, known=known).inputs[0].source == "a or b"


@pytest.mark.parametrize(
    ("operation", "values"),
    [("divide", (42, 0)), ("share_percent", (42, 0)), ("change_percent", (0, 42))],
)
def test_dividing_by_zero_is_explained(operation: str, values: tuple[float, ...]) -> None:
    with pytest.raises(CalculationError, match="zero"):
        run(operation, *values)


def test_a_result_without_end_is_refused() -> None:
    huge = [KnownNumber(1e200, "x")]
    with pytest.raises(CalculationError, match="too large"):
        run("multiply", 1e200, 1e200, known=huge)


@pytest.mark.parametrize(
    "arguments",
    [
        {"operation": "power", "values": [2, 3]},
        {"operation": "add", "values": [1]},
        {"operation": "add", "values": [1] * 13},
        {"operation": "divide", "values": [1, 2, 3]},
        {"operation": "add", "values": ["__import__('os')", 1]},
        {"operation": "add", "values": [float("nan"), 1]},
        {"operation": "add", "values": [float("inf"), 1]},
        {"operation": "add", "values": [1, 2], "code": "print(1)"},
    ],
)
def test_anything_else_is_refused(arguments: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        CalculateArguments.model_validate(arguments)


# Which numbers are known


@pytest.fixture(scope="module")
def jose() -> UserScope:
    return open_scope(load_transactions(WORKBOOK), JOSE)


def query(scope: UserScope, **arguments: Any) -> QueryResult:
    return run_query(scope.rows, Query.model_validate(arguments), today=scope.today)


def test_every_number_in_a_result_can_be_used(jose: UserScope) -> None:
    months = query(jose, metric="spending", period="last_6_months", group_by="month")
    named = {
        each.source: each.value for each in known_numbers([months], build_profile(jose), [500])
    }

    assert named["spending, July to December 2025"] == 15835
    assert named["spending, 2025-11"] == 3099
    assert named["change in spending, 2025-12"] == -419
    assert named["monthly average of spending, July to December 2025"] == 2639.17
    assert named["days in July to December 2025"] == 184
    assert named["average monthly spending"] == 2806.62
    assert named["the user's question"] == 500


def test_sources_say_which_filters_were_used(jose: UserScope) -> None:
    average = query(
        jose,
        metric="spending",
        period="2025-11-10/2025-11-20",
        aggregate="average",
        parent_category=["FOOD", "TRAVEL", "SHOPPING", "HOUSING", "HEALTH", "FINANCE"],
    )
    source = known_numbers([average], build_profile(jose), [])[0].source

    assert source == (
        "average of FOOD TRAVEL SHOPPING HOUSING HEALTH FINANCE spending, "
        "10 November 2025 to 20 November 2025"
    )


def test_an_earlier_calculation_can_be_used_again(jose: UserScope) -> None:
    first = run("percent_of", 20, 1918)
    known = known_numbers([first], build_profile(jose), [])

    assert run("multiply", 383.6, 12, known=known).value == 4603.2


def test_no_result_means_no_numbers(jose: UserScope) -> None:
    empty = query(jose, metric="spending", period="2024-03")
    sources = [each.source for each in known_numbers([empty], build_profile(jose), [])]

    assert not [source for source in sources if "2024" in source]


def test_the_result_is_plain_json() -> None:
    assert json.loads(run("add", 1918, 42).model_dump_json(exclude_none=True)) == {
        "operation": "add",
        "inputs": [{"value": 1918, "source": "travel"}, {"value": 42, "source": "food"}],
        "value": 1960,
    }
