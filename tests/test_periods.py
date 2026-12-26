from datetime import date

import pytest

from vola_pipeline.periods import (
    DateRange,
    Period,
    calendar_month,
    in_words,
    last_month,
    last_n_months,
    parse_period,
    resolve_period,
)

TODAY = date(2025, 12, 31)
FIRST = date(2025, 5, 1)


@pytest.mark.parametrize(
    ("period", "start", "end"),
    [
        ("last_month", date(2025, 11, 1), date(2025, 11, 30)),
        ("last_3_months", date(2025, 10, 1), TODAY),
        ("last_6_months", date(2025, 7, 1), TODAY),
        ("all", FIRST, TODAY),
    ],
)
def test_named_periods_match_the_spec(period: str, start: date, end: date) -> None:
    resolved = resolve_period(Period(period), today=TODAY, first_date=FIRST)

    assert resolved == DateRange(start, end)


def test_unknown_period_name_is_rejected() -> None:
    with pytest.raises(ValueError):
        Period("last_year")


@pytest.mark.parametrize(("months", "period"), [(3, "last_3_months"), (6, "last_6_months")])
def test_month_count_and_named_period_agree(months: int, period: str) -> None:
    named = resolve_period(Period(period), today=TODAY, first_date=FIRST)

    assert last_n_months(months, TODAY) == named


def test_one_month_is_the_current_month_not_the_previous_one() -> None:
    assert last_n_months(1, TODAY) == DateRange(date(2025, 12, 1), TODAY)
    assert last_month(TODAY) == DateRange(date(2025, 11, 1), date(2025, 11, 30))


def test_periods_cross_a_year_boundary() -> None:
    today = date(2026, 1, 15)

    assert last_month(today) == DateRange(date(2025, 12, 1), date(2025, 12, 31))
    assert last_n_months(3, today) == DateRange(date(2025, 11, 1), today)
    assert last_n_months(13, today) == DateRange(date(2025, 1, 1), today)
    assert last_n_months(14, today) == DateRange(date(2024, 12, 1), today)


def test_last_month_from_the_31st_handles_shorter_months() -> None:
    assert last_month(date(2024, 3, 31)) == DateRange(date(2024, 2, 1), date(2024, 2, 29))
    assert last_month(date(2025, 3, 31)) == DateRange(date(2025, 2, 1), date(2025, 2, 28))


@pytest.mark.parametrize("months", [0, -1, 100_000])
def test_impossible_month_counts_are_rejected(months: int) -> None:
    with pytest.raises(ValueError):
        last_n_months(months, TODAY)


@pytest.mark.parametrize(
    ("year", "month", "last_day"), [(2025, 3, 31), (2025, 12, 31), (2024, 2, 29), (2025, 2, 28)]
)
def test_calendar_month_covers_the_whole_month(year: int, month: int, last_day: int) -> None:
    assert calendar_month(year, month) == DateRange(
        date(year, month, 1), date(year, month, last_day)
    )


def test_calendar_month_rejects_month_13() -> None:
    with pytest.raises(ValueError):
        calendar_month(2025, 13)


def test_explicit_months_are_parsed() -> None:
    march = parse_period("2025-03")
    summer = parse_period("2025-06/2025-08")

    assert march == DateRange(date(2025, 3, 1), date(2025, 3, 31))
    assert summer == DateRange(date(2025, 6, 1), date(2025, 8, 31))
    assert resolve_period(march, today=TODAY, first_date=FIRST) == march


def test_every_period_name_is_parsed() -> None:
    assert [parse_period(name) for name in Period] == list(Period)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "last_year",
        "LAST_MONTH",
        "March 2025",
        "2025",
        "2025-3",
        "2025-13",
        "2025-00",
        "0000-01",
        "2025-08/2025-06",  # backwards
        "2025-06/",
        "2025-03\n",
        "\u0662\u0660\u0662\u0665-\u0660\u0663",  # 2025-03 in Arabic digits
    ],
)
def test_unreadable_periods_are_rejected(text: str) -> None:
    with pytest.raises(ValueError):
        parse_period(text)


def test_last_representable_month_does_not_overflow() -> None:
    assert parse_period("9999-12") == DateRange(date(9999, 12, 1), date(9999, 12, 31))


def test_backwards_range_is_rejected() -> None:
    with pytest.raises(ValueError):
        DateRange(TODAY, FIRST)


def test_intersect() -> None:
    data = DateRange(FIRST, TODAY)

    # A lookback longer than the history is cut to the history.
    assert last_n_months(24, TODAY).intersect(data) == data
    # Sharing a single day still counts, because both ends are included.
    assert DateRange(date(2025, 4, 1), FIRST).intersect(data) == DateRange(FIRST, FIRST)
    assert calendar_month(2025, 4).intersect(data) is None


def test_exact_days() -> None:
    assert parse_period("2025-11-14") == DateRange(date(2025, 11, 14), date(2025, 11, 14))
    assert parse_period("2025-11-10/2025-12-05") == DateRange(date(2025, 11, 10), date(2025, 12, 5))


@pytest.mark.parametrize(
    "text", ["2025-02-30", "2025-11-20/2025-11-10", "2025-11-10/2025-12", "2025-11/2025-12-10"]
)
def test_impossible_or_mixed_days_are_refused(text: str) -> None:
    with pytest.raises(ValueError):
        parse_period(text)


@pytest.mark.parametrize(
    ("text", "exact", "words"),
    [
        ("2025-11", False, "November 2025"),
        ("2025-10/2025-12", False, "October to December 2025"),
        ("2025-11-14", True, "14 November 2025"),
        ("2025-11-10/2025-12-05", True, "10 November 2025 to 5 December 2025"),
    ],
)
def test_periods_in_words(text: str, exact: bool, words: str) -> None:
    period = parse_period(text)

    assert isinstance(period, DateRange)
    assert period.is_whole_months is not exact
    assert in_words(period, exact=exact) == words
