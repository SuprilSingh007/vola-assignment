import json
from typing import Any

import httpx2
import pandas as pd
import pytest

from tests.helpers import JOSE, SARAH, WORKBOOK, make_rows
from vola_pipeline.config import Settings
from vola_pipeline.data import load_transactions
from vola_pipeline.decisions import MODELS, DecisionModel, JudgeUnavailableError
from vola_pipeline.grounding import Problem
from vola_pipeline.operations import Query, run_query
from vola_pipeline.output_guard import (
    DecisionModelOutputJudge,
    MockOutputJudge,
    check_data,
    correction,
    create_output_judge,
)
from vola_pipeline.scope import open_scope
from vola_pipeline.tools import ToolOutcome


@pytest.fixture(scope="module")
def transactions() -> pd.DataFrame:
    return load_transactions(WORKBOOK)


def query(transactions: pd.DataFrame, user: str = JOSE, **arguments: object) -> ToolOutcome:
    scope = open_scope(transactions, user)
    arguments = {"metric": "spending", "period": "last_3_months", **arguments}
    result = run_query(scope.rows, Query.model_validate(arguments), today=scope.today)
    return ToolOutcome(tool="query_transactions", result=result)


# Offensive language


def test_only_the_answer_is_sent_to_the_decision_model() -> None:
    requests: list[dict[str, Any]] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        requests.append(json.loads(request.content))
        return httpx2.Response(200, json={"answers": {"offensive": {"noul": 0.4}}})

    model = DecisionModel(
        Settings(openrouter_api_key="sk-test"), transport=httpx2.MockTransport(respond)
    )

    assert DecisionModelOutputJudge(model).offensiveness("You spent $5.") == 0.4
    assert requests[0]["model"] == MODELS[0]
    assert requests[0]["state"] == {"answer": "You spent $5."}
    assert list(requests[0]["questions"]) == ["offensive"]


def test_without_a_key_there_is_no_judgement() -> None:
    with pytest.raises(JudgeUnavailableError):
        create_output_judge(Settings()).offensiveness("You spent $5.")


def test_mock_mode_has_its_own_judge() -> None:
    judge = create_output_judge(Settings(mock_llm=True))

    assert isinstance(judge, MockOutputJudge)
    assert judge.offensiveness("You idiot.") == 1
    assert judge.offensiveness("You spent $5 at Dick's.") == 0


# The correction


def test_the_correction_names_every_problem() -> None:
    text = correction(
        [
            Problem("number", "$2,402"),
            Problem("extreme", "$3,241 as the lowest"),
        ]
    )

    assert "- $2,402: not in any tool result." in text
    assert "- $3,241 as the lowest: the tool results show a different one." in text


# Enough data


def test_few_transactions_lead_to_a_note(transactions: pd.DataFrame) -> None:
    food = query(transactions, parent_category="FOOD")
    data = check_data("You spent $12 on food.", [food, food])

    assert data.enough is False
    assert data.notes == [
        "Note: your food spending for October to December 2025 rests on only 2 transactions, "
        "which is too few to show a pattern."
    ]


def test_one_transaction_is_not_called_transactions() -> None:
    rows = make_rows(
        ("2025-11-05", 9, "COFFEE_FOOD", "Cafe"), ("2025-12-31", -9, "PAY_INCOME", "X")
    )
    result = run_query(
        rows, Query(metric="spending", period="all"), today=rows["transaction_date"].max().date()
    )

    assert check_data("", [ToolOutcome(tool="query_transactions", result=result)]).notes == [
        "Note: your spending for November to December 2025 rests on only 1 transaction, "
        "which is too few to show a pattern."
    ]


@pytest.mark.parametrize(
    "arguments",
    [
        {},  # plenty of transactions
        {"parent_category": "FOOD", "aggregate": "count"},
        {"parent_category": "FOOD", "group_by": "transaction"},
        {"subcategory": "RENT", "period": "last_month"},  # one rent payment is complete
        {"metric": "income", "period": "last_month"},
        {"merchant": "Airbnb", "period": "all"},
        {"min_amount": 325, "parent_category": "TRAVEL", "period": "all"},
    ],
)
def test_other_results_need_no_note(
    transactions: pd.DataFrame, arguments: dict[str, object]
) -> None:
    outcome = query(transactions, **arguments)
    data = check_data("An answer.", [outcome])

    assert outcome.result is not None
    assert (data.enough, data.notes) == (True, [])


def test_an_answer_without_tools_needs_no_note() -> None:
    assert check_data("Hi!", []).enough is True


NEAREST = "June 2025"  # Sarah's travel closest to March 2025


@pytest.mark.parametrize(
    ("answer", "told"),
    [
        ("There is nothing for that month.", False),
        ("There is nothing. Try June.", False),  # of which year?
        ("There is nothing. Try June 2025.", True),
        ("There is nothing. Try **Jun 2025**.", True),
        ("There is nothing. Try 2025-06.", True),
    ],
)
def test_the_user_always_reads_why_nothing_was_found(
    transactions: pd.DataFrame, answer: str, told: bool
) -> None:
    travel = query(transactions, SARAH, parent_category="TRAVEL", period="2025-03")
    data = check_data(answer, [travel])

    assert data.enough is False
    assert (data.notes == []) is told
    assert told or NEAREST in data.notes[0]


def test_one_empty_result_among_others_is_no_reason_for_a_note(transactions: pd.DataFrame) -> None:
    empty = query(transactions, SARAH, parent_category="TRAVEL", period="2025-03")

    assert check_data("You spent a lot.", [empty, query(transactions, SARAH)]).enough is True
