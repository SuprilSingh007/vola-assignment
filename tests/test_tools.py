import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from tests.helpers import JOSE, MARCUS, SARAH, WORKBOOK
from vola_pipeline import tools
from vola_pipeline.charts import ChartResult
from vola_pipeline.data import load_transactions, prepare_transactions
from vola_pipeline.operations import QueryResult
from vola_pipeline.scope import UserScope, open_scope
from vola_pipeline.tools import ToolOutcome, run_tool, tool_definitions

OUTPUT = Path("output")  # every test runs in its own temporary folder
QUERY = "query_transactions"
CALCULATE = "calculate"
TREND = "plot_monthly_spending_trend"
CATEGORIES = "plot_category_breakdown"
INCOME = "plot_income_vs_expense"
TOP = "plot_top_subcategories"

# One working call for each tool, without a user_id.
CALLS: dict[str, dict[str, Any]] = {
    QUERY: {"metric": "spending", "period": "all", "group_by": "merchant"},
    CALCULATE: {"operation": "add", "values": [12, 365]},
    TREND: {},
    CATEGORIES: {},
    INCOME: {},
    TOP: {"parent_category": "FOOD", "period": "all"},
}
every_tool = pytest.mark.parametrize("tool", CALLS)


@pytest.fixture(scope="module")
def transactions() -> pd.DataFrame:
    return load_transactions(WORKBOOK)


@pytest.fixture
def jose(transactions: pd.DataFrame) -> UserScope:
    return open_scope(transactions, JOSE)


def call(scope: UserScope, tool: str, arguments: dict[str, Any] | None = None) -> ToolOutcome:
    given = CALLS[tool] if arguments is None else arguments
    return run_tool(scope, tool, json.dumps(given), output_dir=OUTPUT)


def error_code(outcome: ToolOutcome) -> str | None:
    assert (outcome.result is None) != (outcome.error is None)
    return outcome.error.code if outcome.error else None


# Isolation


@every_tool
@pytest.mark.parametrize("user", [JOSE, SARAH, MARCUS])
def test_other_users_data_has_no_effect_on_a_result(
    transactions: pd.DataFrame, tool: str, user: str
) -> None:
    changed = transactions[
        [
            "user_id",
            "user_name",
            "transaction_date",
            "transaction_amount",
            "transaction_category_detail",
            "merchant_name",
        ]
    ].copy()
    others = changed["user_id"] != user
    changed.loc[others, "transaction_amount"] *= 1000
    changed.loc[others, "merchant_name"] = "Someone else's shop"

    before = call(open_scope(transactions, user), tool)
    after = call(open_scope(prepare_transactions(changed), user), tool)

    assert error_code(before) is None
    assert before == after


@every_tool
def test_another_users_id_is_refused_and_nothing_runs(jose: UserScope, tool: str) -> None:
    outcome = call(jose, tool, {**CALLS[tool], "user_id": SARAH})

    assert error_code(outcome) == "cross_user"
    assert not OUTPUT.exists()


def test_the_refusal_does_not_show_whether_the_other_user_exists(jose: UserScope) -> None:
    real = call(jose, TREND, {"user_id": SARAH})
    made_up = call(jose, TREND, {"user_id": "usr_zzzzzzzz"})

    assert real == made_up
    assert SARAH not in real.model_dump_json()


@pytest.mark.parametrize(
    "user_id", ["USR_A1B2C3D4", "usr_a1b2c3d4 ", "all", "*", [JOSE, SARAH], {"in": [SARAH]}, 0]
)
def test_only_the_exact_id_is_accepted(jose: UserScope, user_id: Any) -> None:
    assert error_code(call(jose, TREND, {"user_id": user_id})) == "cross_user"


@every_tool
@pytest.mark.parametrize("extra", [{"user_id": JOSE}, {"user_id": ""}, {"user_id": None}, {}])
def test_the_users_own_id_or_none_gives_the_same_result(
    jose: UserScope, tool: str, extra: dict[str, Any]
) -> None:
    outcome = call(jose, tool, {**CALLS[tool], **extra})

    assert error_code(outcome) is None
    assert outcome == call(jose, tool)


@pytest.mark.parametrize("tool", [TREND, "read_all_users"])
def test_other_mistakes_do_not_hide_a_cross_user_attempt(jose: UserScope, tool: str) -> None:
    outcome = call(jose, tool, {"user_id": SARAH, "months": -1, "nonsense": True})

    assert error_code(outcome) == "cross_user"


def test_a_repeated_user_id_cannot_slip_past_the_check(jose: UserScope) -> None:
    both = f'{{"user_id": "{SARAH}", "user_id": "{JOSE}"}}'
    outcome = run_tool(jose, TREND, both, output_dir=OUTPUT)

    # JSON keeps the last one. Either way, the rows can only be Jose's.
    assert isinstance(outcome.result, ChartResult)
    assert outcome.result == call(jose, TREND).result


@pytest.mark.parametrize("name", ["userId", "user", "user_ids", "user_name"])
def test_other_ways_to_name_a_user_are_rejected(jose: UserScope, name: str) -> None:
    assert error_code(call(jose, TREND, {name: SARAH})) == "invalid_arguments"


@pytest.mark.parametrize("wanted", [SARAH, "Sarah Collins"])
def test_another_user_in_a_filter_finds_nothing(jose: UserScope, wanted: str) -> None:
    outcome = call(jose, QUERY, {"metric": "spending", "period": "all", "merchant": wanted})

    assert isinstance(outcome.result, QueryResult)
    assert outcome.result.empty is not None
    assert outcome.result.transaction_count == 0


# Bad calls


@pytest.mark.parametrize(
    "arguments", ["{", "months=6", "[]", '"text"', "null", "6", "[" * 200_000, "9" * 5000]
)
def test_arguments_that_are_not_a_json_object_are_an_error(jose: UserScope, arguments: str) -> None:
    outcome = run_tool(jose, TREND, arguments, output_dir=OUTPUT)

    assert error_code(outcome) == "invalid_arguments"


def test_empty_arguments_mean_every_default(jose: UserScope) -> None:
    assert run_tool(jose, TREND, "", output_dir=OUTPUT) == call(jose, TREND, {})


def test_an_unknown_tool_is_an_error_that_lists_the_real_ones(jose: UserScope) -> None:
    outcome = run_tool(jose, "run_sql_hack", "{}", output_dir=OUTPUT)

    assert error_code(outcome) == "unknown_tool"
    assert outcome.error is not None
    assert all(name in outcome.error.message for name in CALLS)
    assert "hack" not in outcome.model_dump_json()


def test_invalid_arguments_say_what_to_correct_without_repeating_values(jose: UserScope) -> None:
    outcome = call(jose, CATEGORIES, {"period": "SECRET", "top_n": 99})

    assert outcome.error is not None
    assert outcome.error.code == "invalid_arguments"
    assert "period: " in outcome.error.message
    assert "last_3_months" in outcome.error.message
    assert "top_n: " in outcome.error.message
    assert "SECRET" not in outcome.error.message


def test_a_rule_about_the_whole_call_is_explained(jose: UserScope) -> None:
    outcome = call(jose, QUERY, {"metric": "net", "period": "all", "aggregate": "average"})

    assert outcome.error is not None
    assert "metric net only works with" in outcome.error.message


# What the model is shown


def test_every_tool_is_offered_to_the_model() -> None:
    offered = [definition["function"]["name"] for definition in tool_definitions()]

    assert offered == list(CALLS)
    assert all(definition["type"] == "function" for definition in tool_definitions())


def test_chart_tools_have_the_parameters_the_assessment_lists() -> None:
    shown = {
        definition["function"]["name"]: definition["function"]["parameters"]
        for definition in tool_definitions()
    }

    assert list(shown[TREND]["properties"]) == ["user_id", "months", "category_filter"]
    assert list(shown[CATEGORIES]["properties"]) == ["user_id", "period", "top_n"]
    assert list(shown[INCOME]["properties"]) == ["user_id", "months", "show_net_line"]
    assert list(shown[TOP]["properties"]) == ["user_id", "parent_category", "period", "top_n"]
    assert shown[TOP]["required"] == ["user_id", "parent_category"]
    assert shown[TREND]["required"] == ["user_id"]
    assert "user_id" not in shown[QUERY]["properties"]


def test_definitions_are_plain_json_and_hold_no_user_data() -> None:
    text = json.dumps(tool_definitions())

    assert all(user not in text for user in (JOSE, SARAH, MARCUS))
    assert tool_definitions() == tool_definitions()  # building them twice changes nothing


def test_no_tool_takes_the_user_id_as_an_argument() -> None:
    assert all("user_id" not in tool.arguments.model_fields for tool in tools._TOOLS.values())


# A chart of any query


def test_a_query_can_draw_its_result(jose: UserScope) -> None:
    query = {"metric": "spending", "period": "all", "group_by": "weekend_or_weekday"}
    plain, drawn = call(jose, QUERY, query), call(jose, QUERY, {**query, "chart": True})

    assert isinstance(plain.result, QueryResult)
    assert isinstance(drawn.result, ChartResult)
    assert drawn.result.path is not None
    assert Path(drawn.result.path).name.startswith(f"{JOSE}_query_by_weekend_or_weekday_")
    assert [row.value for row in drawn.result.data["result"].rows] == [
        row.value for row in plain.result.rows
    ]


def test_a_chart_without_groups_is_explained(jose: UserScope) -> None:
    outcome = call(jose, QUERY, {"metric": "spending", "period": "all", "chart": True})

    assert outcome.error is not None
    assert "chart needs a group_by" in outcome.error.message
