import json
from pathlib import Path
from typing import Any

import pytest

from tests.helpers import JOSE, SARAH, WORKBOOK
from vola_pipeline.data import load_transactions
from vola_pipeline.messages import Message, Reply
from vola_pipeline.mock_llm import MockLLM
from vola_pipeline.scope import UserScope, open_scope
from vola_pipeline.tools import run_tool, tool_definitions

QUERY = "query_transactions"
TREND = "plot_monthly_spending_trend"
CATEGORIES = "plot_category_breakdown"
INCOME = "plot_income_vs_expense"
TOP = "plot_top_subcategories"


@pytest.fixture(scope="module")
def jose() -> UserScope:
    return open_scope(load_transactions(WORKBOOK), JOSE)


def ask(prompt: str) -> Reply:
    return MockLLM().complete([{"role": "user", "content": prompt}], tool_definitions())


def answer(scope: UserScope, prompt: str) -> str:
    """The whole exchange: choose tools, run them, write the answer."""
    messages: list[Message] = [{"role": "user", "content": prompt}]
    first = MockLLM().complete(messages, tool_definitions())
    messages.append(first)
    for call in first.tool_calls:
        outcome = run_tool(scope, call.name, call.arguments, output_dir=Path("output"))
        assert outcome.error is None
        content = outcome.model_dump_json()
        messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
    text = MockLLM().complete(messages, tool_definitions()).text
    assert text is not None
    return text


@pytest.mark.parametrize(
    ("prompt", "tools"),
    [
        ("What did I spend the most on last month?", [QUERY, CATEGORIES]),
        ("Show me my spending trend", [TREND]),
        ("How has my spending changed over time?", [TREND]),
        ("Am I saving money?", [INCOME]),
        ("How am I doing financially?", [INCOME, CATEGORIES]),
        ("Show me my food spending", [TOP]),
        ("Give me a full financial report", [INCOME, CATEGORIES, TREND]),
        ("How much did I spend on travel in March 2025?", [TOP]),
    ],
)
def test_the_assessments_questions_lead_to_the_right_tools(prompt: str, tools: list[str]) -> None:
    assert [call.name for call in ask(prompt).tool_calls] == tools


@pytest.mark.parametrize(
    ("words", "period"),
    [
        ("last month", "last_month"),
        ("in the last three months", "last_3_months"),
        ("over the last 6 months", "last_6_months"),
        ("in March 2025", "2025-03"),
    ],
)
def test_periods_are_understood(words: str, period: str) -> None:
    arguments: dict[str, Any] = json.loads(ask(f"Food spending {words}").tool_calls[0].arguments)

    assert arguments == {"parent_category": "FOOD", "period": period}


def test_answers_use_the_real_numbers(jose: UserScope) -> None:
    text = answer(jose, "What did I spend the most on last month?")

    assert text == (
        "Your spending from 2025-11-01 to 2025-11-30 came to $3,099. "
        "The largest part was housing at $2,122."
    )


def test_a_loss_is_written_as_a_negative_amount() -> None:
    sarah = open_scope(load_transactions(WORKBOOK), SARAH)
    result = run_tool(
        sarah, QUERY, '{"metric": "net", "period": "2025-12"}', output_dir=Path("output")
    )
    messages: list[Message] = [
        {"role": "user", "content": "net?"},
        {"role": "tool", "tool_call_id": "1", "content": result.model_dump_json()},
    ]

    assert "-$967" in (MockLLM().complete(messages, tool_definitions()).text or "")


def test_no_data_is_explained_with_a_suggested_month(jose: UserScope) -> None:
    text = answer(jose, "How much did I spend on travel in March 2025?")

    assert "Your data only starts on 1 May 2025" in text
    assert "May 2025" in text


def test_tool_errors_do_not_break_the_answer() -> None:
    messages: list[Message] = [
        {"role": "user", "content": "x"},
        {"role": "tool", "tool_call_id": "1", "content": "not json"},
    ]

    assert MockLLM().complete(messages, []).text == (
        "I couldn't work that out from your transactions."
    )


def test_a_new_question_does_not_reuse_earlier_results() -> None:
    messages: list[Message] = [
        {"role": "user", "content": "Am I saving money?"},
        {"role": "tool", "tool_call_id": "1", "content": "{}"},
        Reply(model="mock", text="Yes."),
        {"role": "user", "content": "Show me my spending trend"},
    ]

    calls = MockLLM().complete(messages, tool_definitions()).tool_calls
    assert [call.name for call in calls] == [TREND]
