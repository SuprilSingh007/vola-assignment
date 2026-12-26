import json
from collections.abc import Iterable
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from tests.helpers import JOSE, MARCUS, SARAH, TODAY, WORKBOOK, make_rows
from vola_pipeline.calculator import known_numbers
from vola_pipeline.data import load_transactions
from vola_pipeline.grounding import Problem, find_problems, numbers_in
from vola_pipeline.operations import Query, run_query
from vola_pipeline.plain_answer import describe, key_figures
from vola_pipeline.profile import build_profile
from vola_pipeline.scope import UserScope, open_scope
from vola_pipeline.tools import ToolOutcome, run_tool


@pytest.fixture(scope="module")
def transactions() -> pd.DataFrame:
    return load_transactions(WORKBOOK)


@pytest.fixture(scope="module")
def sarah(transactions: pd.DataFrame) -> UserScope:
    return open_scope(transactions, SARAH)


def query(scope: UserScope, **arguments: object) -> ToolOutcome:
    arguments = {"metric": "spending", "period": "last_6_months", **arguments}
    result = run_query(scope.rows, Query.model_validate(arguments), today=scope.today)
    return ToolOutcome(tool="query_transactions", result=result)


def problems(
    scope: UserScope, answer: str, *outcomes: ToolOutcome, question: str = ""
) -> list[str]:
    found = find_problems(
        answer, outcomes, profile=build_profile(scope), today=scope.today, question=question
    )
    return [problem.text for problem in found]


# Sarah's spending by month: Jul 3165, Aug 5333, Sep 6472, Oct 4864, Nov 3241, Dec 5567,
# in total 28642 in 83 transactions. By category: Housing 23884 (83.4%).


@pytest.mark.parametrize(
    "answer",
    [
        "You spent $28,642.",
        "You spent **$28,642** from July to December 2025.",
        "You spent $28642, or 28,642 dollars, or USD in full: 28,642 USD.",
        "You spent $28,642.00.",
        "You spent $28,642.49.",  # the nearest dollar is right
        "You spent \u2212$28,642 net of nothing.",  # signs are left out
        "You made 83 transactions.",
        "You made 83 card purchases over the last six months, or 6 months.",
        "August was $5,333, which is $2,168 more than July.",  # the engine supplies changes
        "That is $4,774 a month on average, or $4,773.67.",
        "Your 3-month view, your top 3 months and the last 12 months.",
        "1. July\n2. August\n3) September",
        "In 2025 you spent $28,642.",
        "I can't show every 2025 transaction.",
        "July 2025, Jul 2025, Jul. 2025, 2025-07, July 1, 2025, 1 July, 1st of July, July 31",
        "From 2025-07-01 to 2025-12-31, or 12/31/2025, or July 1-31, or 1 to 31 July 2025.",
        "| July | 3,165 |\n| August | 5,333 |",
        "I can't predict January 2026.",
        "You may march on. May I help?",
        "",
    ],
)
def test_grounded_answers_pass(sarah: UserScope, answer: str) -> None:
    assert problems(sarah, answer, query(sarah, group_by="month")) == []


@pytest.mark.parametrize(
    ("answer", "found"),
    [
        ("You spent $28,643.", ["$28,643"]),
        ("You spent $28,641.40.", ["$28,641.40"]),
        ("You spent $286,42.", ["$286"]),
        ("You spent $28.6k.", ["$28.6k"]),
        ("You spent $5k in August.", ["$5k"]),
        ("You spent 28,000 dollars.", ["28,000 dollars"]),
        ("You spent about twenty-eight thousand dollars.", ["eight thousand"]),
        ("December is $2,402 above November.", ["$2,402"]),  # really $2,326. Seen live.
        ("That is about $4,777 a month.", ["$4,777"]),  # really $4,774. Seen live.
        ("You made 84 transactions.", ["84 transactions"]),
        ("You made 2,025 transactions.", ["2,025 transactions"]),
        ("You made 2024 transactions.", ["2024 transactions"]),
        ("You made two large purchases.", ["2 large purchases"]),
        ("You have 40 months of data.", ["40 months"]),
        ("You spent it in March 2025.", ["March 2025"]),
        ("You spent it in March.", ["March"]),
        ("You spent it in July 2024.", ["July 2024"]),
        ("You spent it on July 14.", ["July 14"]),
        ("You spent it on 14 July 2025.", ["14 July 2025"]),
        ("You spent it on 2025-07-14.", ["2025-07-14"]),
        ("You spent it on February 31.", ["February 31"]),
        ("In 2023 you spent less.", ["2023"]),
        ("That is 12% of the total.", ["12%"]),
        ("| July | 3,166 |", ["3,166"]),
    ],
)
def test_anything_else_is_reported(sarah: UserScope, answer: str, found: list[str]) -> None:
    assert problems(sarah, answer, query(sarah, group_by="month")) == found


def test_thousands_are_not_read_as_single_dollars(transactions: pd.DataFrame) -> None:
    jose = open_scope(transactions, JOSE)
    food = query(jose, parent_category="FOOD", period="last_3_months")

    assert problems(jose, "You spent $12 on food.", food) == []
    assert problems(jose, "You spent $12k on food.", food) == ["$12k"]


def test_numbers_need_a_tool_result(sarah: UserScope) -> None:
    assert problems(sarah, "You spent $28,642.") == ["$28,642"]


def test_the_profile_counts_as_evidence(sarah: UserScope) -> None:
    answer = "Since May 1, 2025 you spent $4,427 a month on average, and $28,758 on housing."

    assert problems(sarah, answer) == []


def test_another_users_numbers_are_not_grounded(
    transactions: pd.DataFrame, sarah: UserScope
) -> None:
    jose = open_scope(transactions, JOSE)
    answer = describe([query(jose)])

    assert problems(jose, answer, query(jose)) == []
    assert problems(sarah, answer, query(sarah)) == ["$15,835"]


@pytest.mark.parametrize(
    ("percentage", "passes"),
    [("83.4%", True), ("83%", True), ("83 percent", True), ("83.5%", False), ("84%", False)],
)
def test_percentages_match_to_the_digits_shown(
    sarah: UserScope, percentage: str, passes: bool
) -> None:
    outcome = query(sarah, group_by="parent_category")

    assert (problems(sarah, f"Housing is {percentage}.", outcome) == []) is passes


def test_the_share_of_income_is_available(sarah: UserScope) -> None:
    rent = query(sarah, subcategory="RENT", period="all")  # $26,739 of $37,155

    assert problems(sarah, "Rent takes 72% of your income.", rent) == []


def test_the_rest_of_a_list_is_the_one_calculation_that_passes(sarah: UserScope) -> None:
    outcome = query(sarah, group_by="parent_category")
    rest = 28642 - 23884

    assert problems(sarah, f"Housing is $23,884. Everything else is ${rest:,}.", outcome) == []
    assert problems(sarah, f"Other categories combined: ${rest:,}", outcome) == []
    assert problems(sarah, f"Other categories combined: ${rest + 9:,}", outcome) != []
    assert problems(sarah, f"You spent ${rest:,} on travel.", outcome) == [f"${rest:,}"]


def test_merchant_names_with_numbers_are_names() -> None:
    scope = UserScope(
        user_id="usr_1",
        user_name="Ada Test",
        today=TODAY,
        rows=make_rows(
            ("2025-12-03", 99, "SUBSCRIPTIONS_ENTERTAINMENT", "Microsoft 365"),
            ("2025-12-09", 20, "COFFEE_FOOD", "Cafe 1900"),
        ),
    )
    by_merchant = query(scope, group_by="merchant")
    one_by_one = query(scope, group_by="transaction")
    answer = "You paid $99 to **Microsoft 365** and $20 to cafe 1900"

    assert problems(scope, answer, by_merchant) == []
    assert problems(scope, f"{answer} on December 9.", one_by_one) == []
    assert problems(scope, "You paid 365.", by_merchant) == ["365"]


def test_the_length_of_a_list_of_transactions_can_be_named(sarah: UserScope) -> None:
    largest = query(sarah, group_by="transaction", top_n=20)
    answer = "These are the 20 largest transactions of 83. The other 63 transactions are smaller."

    assert problems(sarah, answer, largest) == []
    assert problems(sarah, answer.replace("63", "64"), largest) == ["64 transactions"]
    assert problems(sarah, "You made 20 purchases.", query(sarah)) == ["20 purchases"]


def test_the_number_of_charts_is_checked(sarah: UserScope, tmp_path: Path) -> None:
    charts = [
        run_tool(sarah, name, "{}", output_dir=tmp_path)
        for name in ("plot_monthly_spending_trend", "plot_income_vs_expense")
    ]

    assert problems(sarah, "The two charts below, or 2 charts, show it.", *charts) == []
    assert problems(sarah, "The charts below show it. One chart shows income.", *charts) == []
    # Seen live, above three charts.
    assert problems(sarah, "The four charts below show it.", *charts) == ["four charts"]


def test_the_total_number_of_transactions_is_known(sarah: UserScope) -> None:
    assert problems(sarah, "You have 124 transactions in total.") == []


def test_counts_and_dollars_are_kept_apart(sarah: UserScope) -> None:
    count = query(sarah, aggregate="count")

    assert problems(sarah, "That was 83 purchases.", count) == []
    assert problems(sarah, "That was $83.", count) == ["$83"]


# What the user said


def test_a_month_from_the_question_can_be_named(sarah: UserScope) -> None:
    answer = "I have no data for March 2024."

    assert problems(sarah, answer) == ["March 2024"]
    assert problems(sarah, answer, question="How much was it in March 2024?") == []


@pytest.mark.parametrize(
    ("answer", "passes"),
    [
        ("A $9,999 trip may be too much.", True),
        ("If you have at least $9,999 saved, yes.", True),
        ("Your surplus is well below $9,999.", True),
        ("Your goal is $9,999.", True),
        ("No, you did not spend $9,999.", True),
        ("Your total was $28,642, not $9,999.", True),
        ("That wasn\u2019t $9,999.", True),
        ("Yes, you spent $9,999.", False),
        ("Your rent was $9,999 last month.", False),
        ("Not much: $28,642. You also spent $9,999.", False),
    ],
)
def test_an_amount_from_the_question_can_be_repeated_but_not_confirmed(
    sarah: UserScope, answer: str, passes: bool
) -> None:
    found = problems(sarah, answer, query(sarah), question="I spent $9,999, right?")

    assert (found == []) is passes


# Highest and lowest


@pytest.mark.parametrize(
    "answer",
    [
        # All of these are real answers from Claude Haiku. July ($3,165) was the lowest.
        "- **October:** $4,864\n- **November:** $3,241 (your lowest month)\n- **December:** $5,567",
        "- **November:** $3,241, your lowest month",
        "- **Nov:** $3,241 (lowest)",
        "Jul $3,165 | Nov: $3,241 (lowest) - Dec: $5,567",
        "Nov: $3,241 (lowest) - Jul: $3,165",
        "Spending peaked in September and was lowest in July and November.",
        # And these are variations.
        "Your lowest month was November at $3,241.",
        "The smallest was $3,241.",
        "$3,241 was your lowest.",
        "November was your lowest month.",
        "November 2025 was the lowest.",
        "Your lowest month was November.",
        "It peaked in December.",
        "It peaked at $5,567 in December.",
        "You spent the most in August: $5,333.",
        "$5,333 in August (the highest) and $3,241 in November",
    ],
)
def test_a_wrong_highest_or_lowest_is_reported(sarah: UserScope, answer: str) -> None:
    found = find_problems(
        answer,
        [query(sarah, group_by="month")],
        profile=build_profile(sarah),
        today=sarah.today,
    )

    assert [problem.kind for problem in found] == ["extreme"]


@pytest.mark.parametrize(
    "answer",
    [
        "- **July:** $3,165 (your lowest month)\n- **September:** $6,472 (highest)",
        "It peaked in September at $6,472 and was lowest in July at $3,165.",
        "Your highest month was September ($6,472), and your lowest was July ($3,165).",
        "Highest $6,472, lowest $3,165.",
        "Highest: September, at $6,472. Lowest: July, at $3,165. November was close, at $3,241.",
        "September was your highest-spending month, and July was your lowest at $3,165.",
        "It rose, peaked in September, then fell in December to $5,567.",
        "It went from $3,165 in July (the lowest) to $6,472 in September (the highest).",
        "Your second-highest month was December at $5,567.",
        "The largest drop was in November, to $3,241.",
        "Among the last three months, November was the lowest at $3,241.",
        "The highest since October was $5,567.",
        "Your most recent month was $5,567.",
        "You spent at least $3,241.",
        "Your largest category in November was housing.",
    ],
)
def test_a_right_or_unclear_highest_or_lowest_passes(sarah: UserScope, answer: str) -> None:
    assert problems(sarah, answer, query(sarah, group_by="month")) == []


def test_equal_months_share_the_lowest_place(sarah: UserScope) -> None:
    housing = query(sarah, group_by="month", parent_category="HOUSING", period="all")

    assert problems(sarah, "It was lowest in June and November, at $2,170.", housing) == []
    assert problems(sarah, "It was lowest in June.", housing) == []


def test_any_result_can_support_the_claim(sarah: UserScope) -> None:
    income, spending = query(sarah, metric="income", group_by="month"), query(sarah)

    assert problems(sarah, "Income was highest in November at $4,736.", spending, income) == []
    assert problems(sarah, "Income was lowest at $4,625.", spending, income) != []


def test_a_shortfall_can_be_the_largest(sarah: UserScope) -> None:
    net = query(sarah, metric="net", group_by="month")

    assert problems(sarah, "The largest shortfall was -$1,872 in September.", net) == []
    assert problems(sarah, "The lowest was -$1,872.", net) == []


def test_a_cut_off_list_only_proves_the_end_it_shows(sarah: UserScope) -> None:
    top = query(sarah, group_by="parent_category", top_n=3)
    bottom = query(sarah, group_by="parent_category", top_n=3, sort="smallest_first")
    second, last = (f"${top.result.rows[n].value:,}" for n in (1, 2))  # type: ignore[union-attr]
    second_lowest, third_lowest = (
        f"${bottom.result.rows[n].value:,}"  # type: ignore[union-attr]
        for n in (1, 2)
    )

    assert problems(sarah, f"The largest was {second}.", top) == [f"{second} as the highest"]
    assert problems(sarah, f"The smallest was {last}.", top) == []  # we can't know
    assert problems(sarah, f"The smallest was {second}.", top) == []
    assert problems(sarah, f"The largest was {second_lowest}.", bottom) == []
    assert problems(sarah, f"The smallest was {third_lowest}.", bottom) != []


# Everything together


def test_a_problem_is_reported_once(sarah: UserScope) -> None:
    found = find_problems("$1 and $1", [], profile=build_profile(sarah), today=sarah.today)

    assert found == [Problem("number", "$1")]


@pytest.mark.parametrize("user", [JOSE, SARAH, MARCUS])
def test_answers_written_by_our_own_code_pass(
    transactions: pd.DataFrame, user: str, tmp_path: Path
) -> None:
    scope = open_scope(transactions, user)
    charts = [
        run_tool(scope, name, "{}", output_dir=tmp_path)
        for name in (
            "plot_monthly_spending_trend",
            "plot_category_breakdown",
            "plot_income_vs_expense",
        )
    ]
    travel = query(scope, parent_category="TRAVEL", period="2025-03")

    for outcomes in (key_figures(scope), charts, [travel]):
        assert problems(scope, describe(outcomes), *outcomes) == []


@pytest.mark.parametrize(
    "answer", ["$" * 5000, "1" * 5000, "1," * 5000, "May " * 2000, "the lowest " * 2000, "(" * 5000]
)
def test_strange_answers_are_checked_quickly(sarah: UserScope, answer: str) -> None:
    started = pd.Timestamp.now()
    problems(sarah, answer, query(sarah, group_by="month"))

    assert (pd.Timestamp.now() - started).total_seconds() < 1


def test_the_year_ends_correctly() -> None:
    rows = make_rows(("2024-12-05", 10, "COFFEE_FOOD", "Cafe"))
    scope = UserScope(user_id="usr_1", user_name="Ada", today=date(2024, 12, 31), rows=rows)

    assert problems(scope, "I can't predict January 2025.") == []
    assert problems(scope, "I can't predict January 2026.") == ["January 2026"]


# Calculations


def calculation(
    scope: UserScope,
    operation: str,
    *values: float,
    known: Iterable[ToolOutcome],
    question: str = "",
) -> ToolOutcome:
    results = [outcome.result for outcome in known if outcome.result]
    outcome = run_tool(
        scope,
        "calculate",
        json.dumps({"operation": operation, "values": values}),
        output_dir=Path(),
        known=known_numbers(results, build_profile(scope), numbers_in(question)),
    )
    assert outcome.error is None, outcome.error
    return outcome


@pytest.mark.parametrize("values", [(20, 1758), (1758, 20)])
def test_a_calculated_amount_is_grounded(sarah: UserScope, values: tuple[float, float]) -> None:
    question = "If I cut travel by 20%, how much would I save?"
    travel = query(sarah, parent_category="TRAVEL", period="all")
    saved = calculation(sarah, "percent_of", *values, known=[travel], question=question)
    answer = "Cutting 20% of your $1,758 for travel would save $351.60, or about $352."

    assert problems(sarah, answer, travel, saved, question=question) == []
    assert problems(sarah, answer, travel, question=question) == ["$351.60", "$352", "20%"]
    assert problems(sarah, "You would save $361.", travel, saved) == ["$361"]


def test_a_calculated_percentage_is_not_an_amount(sarah: UserScope) -> None:
    months = query(sarah, group_by="month")
    change = calculation(sarah, "change_percent", 4864, 5567, known=[months])

    assert problems(sarah, "That is 14.5% more, or about 13% more.", months, change) == ["13%"]
    assert problems(sarah, "That is $14.50 more.", months, change) == ["$14.50"]
    # A dash without spaces doesn't make a date of it.
    assert problems(sarah, "You spent more in December 2025\u201414.5%.", months, change) == []


def test_time_until_a_goal(sarah: UserScope) -> None:
    question = "I want to save $5,000 in 10 months. How long will it take?"
    average = query(sarah, metric="net", aggregate="monthly_average", period="all")
    months = calculation(sarah, "divide", 5000, 217.25, known=[average], question=question)

    def check(answer: str) -> list[str]:
        return problems(sarah, answer, average, months, question=question)

    assert check("At $217.25 a month, $5,000 takes 23.01 months, so 24 full months.") == []
    assert check("Your goal of saving $5,000 in 10 months takes about 23 months.") == []
    assert check("It takes 26 months.") == ["26 months"]


def test_a_calculation_does_not_prove_what_the_user_said(sarah: UserScope) -> None:
    question = "I spent $9,999 on rent. What is that per month over 12 months?"
    monthly = calculation(sarah, "divide", 9999, 12, known=[], question=question)
    same = calculation(sarah, "add", 9998, 1, known=[], question="$9,999, $9,998 and 1")

    def check(answer: str, *outcomes: ToolOutcome) -> list[str]:
        return problems(sarah, answer, *outcomes, question=question)

    assert check("Dividing $9,999 by 12 gives $833.25.", monthly) == []
    assert check("You spent $9,999, which is $833.25 a month.", monthly) == ["$9,999"]
    assert check("Your rent was about $9,999.", monthly) == ["$9,999"]
    assert check("You spent $9,999.", same) == ["$9,999"]


def test_only_small_plain_numbers_are_taken_from_the_question(sarah: UserScope) -> None:
    question = "I spent 9999 on 40 trips, right?"

    assert problems(sarah, "You spent 9999.", question=question) == ["9999"]
    assert problems(sarah, "I can't tell for 40 trips.", question=question) == []


def test_limits_on_the_amount_can_be_named(sarah: UserScope) -> None:
    over = query(sarah, aggregate="count", min_amount=501)
    count = over.result.overall  # type: ignore[union-attr]

    assert problems(sarah, f"You made {count} purchases over $500.", over) == []
    assert problems(sarah, "You spent $500.", over) == ["$500"]
    assert problems(sarah, "You made 3 purchases over $700.", over)[0] == "$700"


def test_the_number_of_days_is_known(sarah: UserScope) -> None:
    december = query(sarah, period="2025-12")
    per_day = calculation(sarah, "divide", 5567, 31, known=[december])

    assert problems(sarah, "That is $179.58 a day over 31 days.", december, per_day) == []


@pytest.mark.parametrize(
    ("question", "numbers"),
    [
        ("Cut 20% of it", [20, 0.2, 80]),
        ("Save $10k by June 2025", [10_000]),
        ("Save $1.5 million", [1_500_000]),
        ("10,000 dollars in 5 years", [10_000, 5]),
        ("half of it, or a third", [50, 0.5, 2, pytest.approx(33.33, abs=0.01), 1 / 3, 3]),
        ("ten months at double the rate", [10, 2]),
        ("How much on 14 November 2025?", []),
        ("How am I doing?", []),
    ],
)
def test_numbers_in_the_question(question: str, numbers: list[float]) -> None:
    assert numbers_in(question) == numbers
