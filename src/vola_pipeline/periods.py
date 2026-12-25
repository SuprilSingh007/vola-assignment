"""Turning "last month" or "6 months" into exact dates. This is the only place that does so.

Periods are whole calendar months counted back from `today`, as the spec defines them:

- `last_month` is the previous month and leaves out the current one.
- `last_3_months`, `last_6_months` and any month count include the current month.

So with today = 31 December 2025, last_month is November and last_3_months is October-December.
"""

from dataclasses import dataclass
from datetime import date, timedelta
from enum import StrEnum


class Period(StrEnum):
    LAST_MONTH = "last_month"
    LAST_3_MONTHS = "last_3_months"
    LAST_6_MONTHS = "last_6_months"
    ALL = "all"


@dataclass(frozen=True)
class DateRange:
    """A range of days. Both ends are included."""

    start: date
    end: date

    def __post_init__(self) -> None:
        if self.start > self.end:
            raise ValueError(f"start {self.start} is after end {self.end}")

    def intersect(self, other: "DateRange") -> "DateRange | None":
        """The days both ranges share, or None if they share none."""
        start, end = max(self.start, other.start), min(self.end, other.end)
        return DateRange(start, end) if start <= end else None


def calendar_month(year: int, month: int) -> DateRange:
    """One full month, for questions such as "in March 2025"."""
    start = date(year, month, 1)
    next_month = (start + timedelta(days=31)).replace(day=1)
    return DateRange(start, next_month - timedelta(days=1))


def last_month(today: date) -> DateRange:
    end = today.replace(day=1) - timedelta(days=1)
    return DateRange(end.replace(day=1), end)


def last_n_months(months: int, today: date) -> DateRange:
    """The current month and the `months - 1` before it, ending today."""
    if months < 1:
        raise ValueError(f"months must be at least 1, got {months}")
    # Count months from year 0 so that crossing a year boundary needs no special case.
    first = today.year * 12 + (today.month - 1) - (months - 1)
    return DateRange(date(first // 12, first % 12 + 1, 1), today)


def resolve_period(period: Period, *, today: date, first_date: date) -> DateRange:
    """Dates for a named period. `first_date` is where `all` starts."""
    match period:
        case Period.LAST_MONTH:
            return last_month(today)
        case Period.LAST_3_MONTHS:
            return last_n_months(3, today)
        case Period.LAST_6_MONTHS:
            return last_n_months(6, today)
        case Period.ALL:
            return DateRange(first_date, today)
