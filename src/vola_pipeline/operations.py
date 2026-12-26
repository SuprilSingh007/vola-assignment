"""The calculations the model may ask for.

The model never writes code. It fills in a `Query`, which is validated before anything runs, and
`run_query` does the arithmetic. A `Query` has no user field: it runs on the rows it is given, and
those must belong to a single user.

`QueryResult` holds every number the answer is allowed to use, with the dates and filters behind
it. It goes to the model, to the caller in `data_summary`, and to the hallucination check.
"""

import itertools
from datetime import date, timedelta
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field, model_validator

from vola_pipeline.arguments import Categories, PeriodText, ToolArguments
from vola_pipeline.data import date_range
from vola_pipeline.periods import DateRange, parse_period, resolve_period

MAX_ROWS = 50

MERCHANT = "merchant_name"
GROUP_COLUMNS = {
    "parent_category": "parent_category",
    "subcategory": "transaction_category_detail",  # the full code, so the parent stays visible
    "merchant": MERCHANT,
}
DAYS_OF_WEEK = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
SATURDAY = 5  # Monday is 0

type Group = tuple[str, int | float]

# Literals rather than enums, because they keep the JSON schema flat for smaller models.
Metric = Literal["spending", "income", "net"]
Aggregate = Literal["total", "count", "average", "median", "monthly_average"]
GroupBy = Literal[
    "month",
    "parent_category",
    "subcategory",
    "merchant",
    "transaction",
    "day_of_week",
    "weekend_or_weekday",
]
Days = Literal["weekdays", "weekends"]
Sort = Literal["largest_first", "smallest_first", "by_name"]
EmptyReason = Literal["no_match", "wrong_metric", "before_data", "after_data", "none_in_period"]


class Query(ToolArguments):
    """One calculation: filter, then group, then aggregate, then sort, then keep the top n."""

    metric: Metric = Field(description="Money out, money in, or net (income minus spending).")
    period: PeriodText
    aggregate: Aggregate = Field(
        default="total",
        description=(
            "total: sum of dollars. count: number of transactions. average: dollars per "
            "transaction, not per day. median: the middle transaction. monthly_average: dollars "
            "per calendar month. For a daily average, divide the total by days_covered."
        ),
    )
    group_by: GroupBy | None = Field(
        default=None,
        description=(
            "Split the result into groups. Use transaction to list single transactions. "
            "Leave out for one overall number."
        ),
    )
    parent_category: Categories | None = Field(
        default=None,
        description='Only this parent category, e.g. "FOOD", or several: ["FOOD", "TRAVEL"].',
    )
    subcategory: Categories | None = Field(
        default=None, description='Only this subcategory, e.g. "COFFEE", or several.'
    )
    merchant: str | None = Field(
        default=None, max_length=100, description="Only merchants whose name contains this."
    )
    min_amount: int | None = Field(
        default=None,
        ge=0,
        description="Only transactions of at least this many dollars. For over $500, use 501.",
    )
    max_amount: int | None = Field(
        default=None,
        ge=0,
        description="Only transactions of at most this many dollars. For under $500, use 499.",
    )
    days: Days | None = Field(
        default=None,
        description="Only Monday to Friday, or only Saturday and Sunday. To compare them, use "
        "group_by weekend_or_weekday instead.",
    )
    sort: Sort | None = Field(
        default=None,
        description="Default: by_name (oldest first) for months, otherwise largest_first.",
    )
    top_n: int | None = Field(
        default=None, ge=1, le=MAX_ROWS, description="Keep only the first n groups."
    )

    @model_validator(mode="after")
    def _check_combination(self) -> "Query":
        if self.metric == "net" and self.aggregate not in ("total", "monthly_average"):
            raise ValueError("metric net only works with aggregate total or monthly_average")
        if self.group_by == "month" and self.aggregate == "monthly_average":
            raise ValueError("monthly_average can't be grouped by month; use total instead")
        if self.group_by == "transaction" and self.aggregate != "total":
            raise ValueError("group_by transaction only works with aggregate total")
        if self.group_by is None and (self.top_n is not None or self.sort is not None):
            raise ValueError("sort and top_n need a group_by")
        if self.metric == "net" and (self.min_amount is not None or self.max_amount is not None):
            raise ValueError("min_amount and max_amount need metric spending or income")
        by_month = self.aggregate == "monthly_average" or self.group_by == "month"
        if by_month and self.has_exact_days:
            raise ValueError("monthly figures need whole months, such as 2025-11")
        return self

    @property
    def has_exact_days(self) -> bool:
        """Whether the period starts or ends within a month, because the user asked for that."""
        period = parse_period(self.period)
        return isinstance(period, DateRange) and not period.is_whole_months

    @property
    def categories(self) -> list[str]:
        """Every category this query is limited to."""
        given = (self.subcategory, self.parent_category)
        return [name for each in given if each for name in _as_list(each)]


def _as_list(value: str | list[str]) -> list[str]:
    return [value] if isinstance(value, str) else value


class ResultRow(BaseModel):
    group: str
    value: int | float
    share_percent: float | None = None
    change_from_previous_month: int | None = None


class Extreme(BaseModel):
    """The highest or lowest month, or several when they are equal."""

    groups: list[str]
    value: int | float


class EmptyResult(BaseModel):
    """Why nothing was found, and the nearest month that does have matching transactions."""

    reason: EmptyReason
    message: str
    suggested_period: str | None = None


class QueryResult(BaseModel):
    query: Query
    requested: DateRange
    # The part of `requested` the user has data for. Averages and zero months are based on this.
    covered: DateRange | None = None
    months_covered: int
    days_covered: int = 0  # only the weekdays or weekends if `days` asks for those
    transaction_count: int
    # The aggregate over everything selected, including groups that top_n left out.
    overall: int | float | None = None
    rows: list[ResultRow] = []
    groups_left_out: int = 0
    # Only by month. Those rows are in order of time, and models then misjudge which is lowest.
    highest: Extreme | None = None
    lowest: Extreme | None = None
    monthly_average: float | None = None  # of the monthly totals
    # `overall` as a share of all income in the same period, for "how much of my income is rent?".
    percent_of_income: float | None = None
    matched_merchants: list[str] | None = None
    empty: EmptyResult | None = None


def run_query(rows: pd.DataFrame, query: Query, *, today: date) -> QueryResult:
    """Run `query` on one user's prepared transactions."""
    if rows["user_id"].nunique() != 1:
        raise ValueError("run_query needs the rows of exactly one user")

    # Up to today, not the user's last transaction: a quiet month since then is a real zero.
    data = DateRange(date_range(rows).start, today)
    requested = resolve_period(parse_period(query.period), today=today, first_date=data.start)
    covered = requested.intersect(data)

    filtered = _apply_filters(rows, query)
    valued = _add_value(filtered, query.metric)
    matching = _apply_limits(valued, query)
    selected = matching.iloc[:0] if covered is None else _within(matching, covered)
    months = [] if covered is None else _months(covered)

    if selected.empty:
        return QueryResult(
            query=query,
            requested=requested,
            covered=covered,
            months_covered=len(months),
            days_covered=_count_days(covered, query.days),
            transaction_count=0,
            empty=_explain_empty(filtered, valued, matching, query, requested, data),
        )

    overall = _aggregate(selected["value"], query.aggregate, len(months))
    groups = _sort(_group(selected, query, months), query)
    highest, lowest = _extremes(groups) if query.group_by == "month" else (None, None)
    changes = _monthly_changes(groups, query)
    limit = query.top_n or MAX_ROWS
    has_share = query.aggregate == "total" and query.metric != "net"
    return QueryResult(
        query=query,
        requested=requested,
        covered=covered,
        months_covered=len(months),
        days_covered=_count_days(covered, query.days),
        transaction_count=len(selected),
        overall=overall,
        rows=[
            ResultRow(
                group=name,
                value=value,
                share_percent=round(100 * value / overall, 1) if has_share else None,
                change_from_previous_month=changes.get(name),
            )
            for name, value in groups[:limit]
        ],
        groups_left_out=max(0, len(groups) - limit),
        highest=highest,
        lowest=lowest,
        monthly_average=(
            _aggregate(selected["value"], "monthly_average", len(months)) if changes else None
        ),
        percent_of_income=_percent_of_income(rows, query, covered, overall),
        matched_merchants=(
            sorted(selected[MERCHANT].unique()) if query.merchant is not None else None
        ),
    )


def _apply_filters(rows: pd.DataFrame, query: Query) -> pd.DataFrame:
    if query.parent_category is not None:
        rows = rows[rows["parent_category"].isin(_as_list(query.parent_category))]
    if query.subcategory is not None:
        # Accept the full code too, because that is how subcategories appear in results.
        wanted = _as_list(query.subcategory)
        short = rows["subcategory"].isin(wanted)
        full = rows["transaction_category_detail"].isin(wanted)
        rows = rows[short | full]
    if query.days is not None:
        weekend = rows["transaction_date"].dt.day_of_week >= SATURDAY
        rows = rows[weekend if query.days == "weekends" else ~weekend]
    if query.merchant is not None:
        rows = rows[rows[MERCHANT].map(lambda name: _same_merchant(query.merchant, name))]
    return rows


def _same_merchant(wanted: str | None, name: str) -> bool:
    """Match "trader joes" to "Trader Joe's", and "amazon" to "Amazon Refund" as well."""
    needle, full = _letters_and_digits(wanted or ""), _letters_and_digits(name)
    # One or two characters would appear inside many names, so those must match fully ("BP").
    return needle in full if len(needle) >= 3 else needle == full


def _letters_and_digits(text: str) -> str:
    return "".join(character for character in text.casefold() if character.isalnum())


def _add_value(rows: pd.DataFrame, metric: Metric) -> pd.DataFrame:
    """Add the number to aggregate, leaving out rows the metric isn't about.

    Without that, a salary would count as a $0 purchase and drag down average spending.
    """
    if metric == "net":
        return rows.assign(value=rows["income"] - rows["spending"])
    rows = rows[rows[metric] > 0]
    return rows.assign(value=rows[metric])


def _apply_limits(rows: pd.DataFrame, query: Query) -> pd.DataFrame:
    if query.min_amount is not None:
        rows = rows[rows["value"] >= query.min_amount]
    if query.max_amount is not None:
        rows = rows[rows["value"] <= query.max_amount]
    return rows


def _count_days(period: DateRange | None, days: Days | None) -> int:
    if period is None:
        return 0
    every = [period.start + timedelta(days=n) for n in range((period.end - period.start).days + 1)]
    weekends = sum(day.weekday() >= SATURDAY for day in every)
    return {None: len(every), "weekends": weekends, "weekdays": len(every) - weekends}[days]


def _within(rows: pd.DataFrame, period: DateRange) -> pd.DataFrame:
    start, end = pd.Timestamp(period.start), pd.Timestamp(period.end)
    return rows[rows["transaction_date"].between(start, end)]


def _months(period: DateRange) -> list[str]:
    return [str(month) for month in pd.period_range(period.start, period.end, freq="M")]


def _aggregate(values: "pd.Series[int]", aggregate: Aggregate, months: int) -> int | float:
    match aggregate:
        case "total":
            return int(values.sum())
        case "count":
            return len(values)
        case "average":
            return round(float(values.mean()), 2)
        case "median":
            return round(float(values.median()), 2)
        case "monthly_average":
            return round(int(values.sum()) / months, 2)


def _group(selected: pd.DataFrame, query: Query, months: list[str]) -> list[Group]:
    if query.group_by is None:
        return []
    if query.group_by == "transaction":
        # Not merged by label: two identical purchases stay two rows.
        names = selected["transaction_date"].dt.strftime("%Y-%m-%d") + " " + selected[MERCHANT]
        return [(name, int(value)) for name, value in zip(names, selected["value"], strict=True)]

    weekday = selected["transaction_date"].dt.day_of_week
    if query.group_by == "month":
        labels = selected["month"].dt.strftime("%Y-%m")
    elif query.group_by == "day_of_week":
        labels = weekday.map(DAYS_OF_WEEK.__getitem__)
    elif query.group_by == "weekend_or_weekday":
        labels = weekday.map(lambda day: "weekend" if day >= SATURDAY else "weekday")
    else:
        labels = selected[GROUP_COLUMNS[query.group_by]]
    groups = {
        str(name): _aggregate(values, query.aggregate, len(months))
        for name, values in selected["value"].groupby(labels)
    }
    if query.group_by == "month" and query.aggregate in ("total", "count"):
        # A month without transactions is a real $0. It has no average, so it is left out there.
        groups = {month: groups.get(month, 0) for month in months}
    return list(groups.items())


def _sort(groups: list[Group], query: Query) -> list[Group]:
    by_name = sorted(groups)
    if query.group_by == "day_of_week":
        by_name.sort(key=lambda group: DAYS_OF_WEEK.index(group[0]))
    order = query.sort or ("by_name" if query.group_by == "month" else "largest_first")
    if order == "by_name":
        return by_name
    # Sorting is stable, so equal values stay in name order and results never flicker.
    return sorted(by_name, key=lambda group: group[1], reverse=order == "largest_first")


def _percent_of_income(
    rows: pd.DataFrame, query: Query, covered: DateRange | None, overall: int | float
) -> float | None:
    if query.metric == "income" or query.aggregate != "total" or covered is None:
        return None
    if query.has_exact_days:  # pay comes once or twice a month, so ten days say nothing
        return None
    income = int(_within(rows, covered)["income"].sum())
    return round(100 * overall / income, 1) if income else None


def _extremes(groups: list[Group]) -> tuple[Extreme | None, Extreme | None]:
    values = [value for _, value in groups]
    if len(set(values)) < 2:  # nothing stands out
        return None, None
    highest, lowest = (
        Extreme(groups=sorted(name for name, value in groups if value == extreme), value=extreme)
        for extreme in (max(values), min(values))
    )
    return highest, lowest


def _monthly_changes(groups: list[Group], query: Query) -> dict[str, int]:
    """Dollars more or less than the month before, for every month but the first."""
    if query.group_by != "month" or query.aggregate != "total":
        return {}
    by_month = sorted(groups)
    return {
        name: int(value - before) for (_, before), (name, value) in itertools.pairwise(by_month)
    }


def _explain_empty(
    filtered: pd.DataFrame,
    valued: pd.DataFrame,
    matching: pd.DataFrame,
    query: Query,
    requested: DateRange,
    data: DateRange,
) -> EmptyResult:
    if filtered.empty:
        # Don't repeat the filter text: it comes from the model, so it isn't safe to echo.
        what = "that category or merchant" if query.days is None else "those filters"
        return EmptyResult(reason="no_match", message=f"None of your transactions match {what}.")
    if matching.empty and not valued.empty:
        return EmptyResult(
            reason="no_match",
            message="None of the matching transactions is within those amounts.",
        )
    if matching.empty:
        other = "income" if query.metric == "spending" else "spending"
        return EmptyResult(
            reason="wrong_metric",
            message=f"The matching transactions are {other}, not {query.metric}.",
        )

    reason: EmptyReason
    if requested.end < data.start:
        reason, why = "before_data", f"Your data only starts on {_day(data.start)}."
    elif requested.start > data.end:
        reason, why = "after_data", f"Your data only runs to {_day(data.end)}."
    else:
        reason, why = "none_in_period", "You have no matching transactions in that period."
    nearest = _nearest_month(matching, requested)
    return EmptyResult(
        reason=reason,
        message=f"{why} The nearest month with matching transactions is {nearest:%B %Y}.",
        suggested_period=f"{nearest:%Y-%m}",
    )


def _nearest_month(matching: pd.DataFrame, requested: DateRange) -> date:
    """The closest month outside `requested`. The later one wins a tie."""

    def distance(month: date) -> int:
        before = _month_number(requested.start) - _month_number(month)
        after = _month_number(month) - _month_number(requested.end)
        return max(before, after)

    months: list[date] = sorted(matching["month"].dt.date.unique(), reverse=True)
    return min(months, key=distance)


def _month_number(day: date) -> int:
    return day.year * 12 + day.month


def _day(day: date) -> str:
    return f"{day.day} {day:%B %Y}"
