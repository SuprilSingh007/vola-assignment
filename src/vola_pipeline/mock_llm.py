"""A stand-in for the language model that works offline (MOCK_LLM=1).

It picks tools by keyword and then writes the answer from the tool results, like the real model,
so a mock run goes through the same steps and uses the same real numbers. It is always the same
for the same question. It doesn't understand language and isn't meant to.
"""

import json
import re
from contextlib import suppress
from datetime import date
from typing import Any

from pydantic import ValidationError

from vola_pipeline.limits import Allowance
from vola_pipeline.messages import Message, Reply, ToolCall
from vola_pipeline.plain_answer import describe
from vola_pipeline.tools import ToolOutcome

MONTHS = [f"{date(2000, month, 1):%B}".lower() for month in range(1, 13)]
CATEGORIES = {
    "FOOD": "food groceries restaurants coffee eating",
    "TRAVEL": "travel flights hotels vacation trips",
    "HOUSING": "housing rent mortgage",
    "TRANSPORT": "transport fuel gas parking",
    "SHOPPING": "shopping clothes",
    "ENTERTAINMENT": "entertainment movies games",
    "HEALTH": "health medical pharmacy",
    "EDUCATION": "education courses tuition",
    "PETS": "pets pet",
}

type Choice = tuple[str, dict[str, Any]]


class MockLLM:
    def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        *,
        must_answer: bool = False,
        allowance: Allowance | None = None,
    ) -> Reply:
        prompt = ""
        results: list[str] = []
        for message in messages:
            if isinstance(message, Reply):
                continue
            if message["role"] == "user":  # a new question, so earlier results don't count
                prompt, results = message["content"], []
            elif message["role"] == "tool":
                results.append(message["content"])
        if results or must_answer or not tools:
            return Reply(model="mock", text=_write_answer(results))
        calls = [
            ToolCall(id=f"mock_{number}", name=name, arguments=json.dumps(arguments))
            for number, (name, arguments) in enumerate(_choose_tools(prompt.lower()), start=1)
        ]
        return Reply(model="mock", tool_calls=calls)


def _choose_tools(prompt: str) -> list[Choice]:
    words = set(re.findall(r"[a-z]+", prompt))
    period = _period(prompt)
    in_period = {"period": period} if period else {}
    trend: Choice = ("plot_monthly_spending_trend", {})
    income: Choice = ("plot_income_vs_expense", {})
    breakdown: Choice = ("plot_category_breakdown", in_period)

    if "report" in words:
        return [income, breakdown, trend]
    for category, keywords in CATEGORIES.items():
        if words & set(keywords.split()):
            return [("plot_top_subcategories", {"parent_category": category, **in_period})]
    if words & {"financially", "finances"}:
        return [income, breakdown]
    if words & {"saving", "savings", "save", "bleeding", "income", "earn"}:
        return [income]
    if words & {"trend", "changed", "changing", "time"}:
        return [trend]
    query = {
        "metric": "spending",
        "group_by": "parent_category",
        "period": period or "last_3_months",
    }
    return [("query_transactions", query), breakdown]


def _period(prompt: str) -> str | None:
    if "last month" in prompt:
        return "last_month"
    if re.search(r"last (3|three) months", prompt):
        return "last_3_months"
    if re.search(r"last (6|six) months", prompt):
        return "last_6_months"
    named = re.search(rf"({'|'.join(MONTHS)}) (\d{{4}})", prompt)
    return f"{named[2]}-{MONTHS.index(named[1]) + 1:02}" if named else None


def _write_answer(results: list[str]) -> str:
    outcomes: list[ToolOutcome] = []
    for content in results:
        with suppress(ValidationError):
            outcomes.append(ToolOutcome.model_validate_json(content))
    return describe(outcomes) or "I couldn't work that out from your transactions."
