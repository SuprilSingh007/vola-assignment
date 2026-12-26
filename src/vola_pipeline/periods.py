"""Turning "last month" or "6 months" into exact dates. This is the only place that does so.

Periods are whole calendar months counted back from `today`, as the spec defines them:

- `last_month` is the previous month and leaves out the current one.
- `last_3_months`, `last_6_months` and any month count include the current month.

So with today = 31 December 2025, last_month is November and last_3_months is October-December.

Beyond the spec's four names, a period can be one month ("2025-03"), a run of months
("2025-06/2025-08", the ISO 8601 way to write an interval), one day ("2025-11-14") or a run of days
("2025-11-10/2025-11-20"), for questions that name one.
"""

import re
from calendar import monthrange
from dataclasses import dataclass
from datetime import date, timedelta
from enum import StrEnum

DAY = r"[0-9]{4}-[0-9]{2}-[0-9]{2}"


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

    @property
    def is_whole_months(self) -> bool:
        return self.start.day == 1 and (self.end + timedelta(days=1)).day == 1


def calendar_month(year: int, month: int) -> DateRange:
    """One full month, for questions such as "in March 2025"."""
    return DateRange(date(year, month, 1), date(year, month, monthrange(year, month)[1]))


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


def in_words(period: DateRange, *, exact: bool = False) -> str:
    """A period as "October to December 2025", or `exact` with its days."""
    start, end = period.start, period.end
    if exact:
        last = f"{end.day} {end:%B %Y}"
        return last if start == end else f"{start.day} {start:%B %Y} to {last}"
    if (start.year, start.month) == (end.year, end.month):
        return f"{end:%B %Y}"
    if start.year == end.year:
        return f"{start:%B} to {end:%B %Y}"
    return f"{start:%B %Y} to {end:%B %Y}"


def parse_period(text: str) -> Period | DateRange:
    """Read a period name, months or days, as described above, or raise ValueError."""
    if text in list(Period):
        return Period(text)
    if days := re.fullmatch(rf"({DAY})(?:/({DAY}))?", text):
        start = date.fromisoformat(days[1])
        return DateRange(start, date.fromisoformat(days[2]) if days[2] else start)
    match = re.fullmatch(r"([0-9]{4})-([0-9]{2})(?:/([0-9]{4})-([0-9]{2}))?", text)
    if match is None:
        names = ", ".join(Period)
        raise ValueError(
            f"period must be one of {names}, or YYYY-MM, or YYYY-MM/YYYY-MM, "
            "or YYYY-MM-DD, or YYYY-MM-DD/YYYY-MM-DD"
        )
    year, month, end_year, end_month = match.groups()
    first = calendar_month(int(year), int(month))
    if end_year is None:
        return first
    return DateRange(first.start, calendar_month(int(end_year), int(end_month)).end)


def resolve_period(period: Period | DateRange, *, today: date, first_date: date) -> DateRange:
    """Exact dates for a parsed period. `first_date` is where `all` starts."""
    match period:
        case DateRange():
            return period
        case Period.LAST_MONTH:
            return last_month(today)
        case Period.LAST_3_MONTHS:
            return last_n_months(3, today)
        case Period.LAST_6_MONTHS:
            return last_n_months(6, today)
        case Period.ALL:
            return DateRange(first_date, today)
