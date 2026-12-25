"""The calculations the model may ask for.

The model never writes code. It fills in a `Query`, which is validated before anything runs, and
`run_query` does the arithmetic. A `Query` has no user field: it runs on the rows it is given, and
those must belong to a single user.

`QueryResult` holds every number the answer is allowed to use, with the dates and filters behind
it. It goes to the model, to the caller in `data_summary`, and to the hallucination check.
"""

import re
from datetime import date
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from vola_pipeline.data import date_range
from vola_pipeline.periods import DateRange, parse_period, resolve_period

MAX_ROWS = 50

MERCHANT = "merchant_name"
GROUP_COLUMNS = {
    "parent_category": "parent_category",
    "subcategory": "transaction_category_detail",  # the full code, so the parent stays visible
    "merchant": MERCHANT,
}

type Group = tuple[str, int | float]

# Literals rather than enums, because they keep the JSON schema flat for smaller models.
Metric = Literal["spending", "income", "net"]
Aggregate = Literal["total", "count", "average", "monthly_average"]
GroupBy = Literal["month", "parent_category", "subcategory", "merchant", "transaction"]
Sort = Literal["largest_first", "smallest_first", "by_name"]
EmptyReason = Literal["no_match", "wrong_metric", "before_data", "after_data", "none_in_period"]


class Query(BaseModel):
    """One calculation: filter, then group, then aggregate, then sort, then keep the top n."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric: Metric = Field(description="Money out, money in, or net (income minus spending).")
    period: str = Field(
        description=(
            "last_month, last_3_months, last_6_months, all, one month as YYYY-MM, "
            "or a run of months as YYYY-MM/YYYY-MM."
        )
    )
    aggregate: Aggregate = Field(
        default="total",
        description=(
            "total: sum of dollars. count: number of transactions. average: dollars per "
            "transaction. monthly_average: dollars per calendar month."
        ),
    )
    group_by: GroupBy | None = Field(
        default=None,
        description=(
            "Split the result into groups. Use transaction to list single transactions. "
            "Leave out for one overall number."
        ),
    )
    parent_category: str | None = Field(
        default=None, max_length=100, description="Only this parent category, e.g. FOOD."
    )
    subcategory: str | None = Field(
        default=None, max_length=100, description="Only this subcategory, e.g. COFFEE."
    )
    merchant: str | None = Field(
        default=None, max_length=100, description="Only merchants whose name contains this."
    )
    sort: Sort | None = Field(
        default=None,
        description="Default: by_name (oldest first) for months, otherwise largest_first.",
    )
    top_n: int | None = Field(
        default=None, ge=1, le=MAX_ROWS, description="Keep only the first n groups."
    )

    @model_validator(mode="before")
    @classmethod
    def _treat_blank_as_not_given(cls, data: Any) -> Any:
        # Models often send "" or null for options they don't need.
        if isinstance(data, dict):
            return {key: value for key, value in data.items() if value not in (None, "")}
        return data

    @field_validator("period")
    @classmethod
    def _check_period(cls, value: str) -> str:
        parse_period(value)
        return value

    @field_validator("parent_category", "subcategory")
    @classmethod
    def _normalize_category(cls, value: str) -> str:
        return re.sub(r"\s+", "_", value.strip()).upper()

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
        return self


class ResultRow(BaseModel):
    group: str
    value: int | float
    share_percent: float | None = None


class EmptyResult(BaseModel):
    """Why nothing was found, and the nearest month that does have matching transactions."""

    reason: EmptyReason
    message: str
    suggested_period: str | None = None


class QueryResult(BaseModel):
    query: Query
    requested: DateRange
    # The part of `requested` the user has data for. Averages and zero months are based on this.
    covered: DateRange | None
    months_covered: int
    transaction_count: int
    # The aggregate over everything selected, including groups that top_n left out.
    overall: int | float | None = None
    rows: list[ResultRow] = []
    groups_left_out: int = 0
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
    matching = _add_value(filtered, query.metric)
    selected = matching.iloc[:0] if covered is None else _within(matching, covered)
    months = [] if covered is None else _months(covered)

    if selected.empty:
        return QueryResult(
            query=query,
            requested=requested,
            covered=covered,
            months_covered=len(months),
            transaction_count=0,
            empty=_explain_empty(filtered, matching, query, requested, data),
        )

    overall = _aggregate(selected["value"], query.aggregate, len(months))
    groups = _sort(_group(selected, query, months), query)
    limit = query.top_n or MAX_ROWS
    has_share = query.aggregate == "total" and query.metric != "net"
    return QueryResult(
        query=query,
        requested=requested,
        covered=covered,
        months_covered=len(months),
        transaction_count=len(selected),
        overall=overall,
        rows=[
            ResultRow(
                group=name,
                value=value,
                share_percent=round(100 * value / overall, 1) if has_share else None,
            )
            for name, value in groups[:limit]
        ],
        groups_left_out=max(0, len(groups) - limit),
        matched_merchants=(
            sorted(selected[MERCHANT].unique()) if query.merchant is not None else None
        ),
    )


def _apply_filters(rows: pd.DataFrame, query: Query) -> pd.DataFrame:
    if query.parent_category is not None:
        rows = rows[rows["parent_category"] == query.parent_category]
    if query.subcategory is not None:
        # Accept the full code too, because that is how subcategories appear in results.
        short = rows["subcategory"] == query.subcategory
        full = rows["transaction_category_detail"] == query.subcategory
        rows = rows[short | full]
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
        case "monthly_average":
            return round(int(values.sum()) / months, 2)


def _group(selected: pd.DataFrame, query: Query, months: list[str]) -> list[Group]:
    if query.group_by is None:
        return []
    if query.group_by == "transaction":
        # Not merged by label: two identical purchases stay two rows.
        names = selected["transaction_date"].dt.strftime("%Y-%m-%d") + " " + selected[MERCHANT]
        return [(name, int(value)) for name, value in zip(names, selected["value"], strict=True)]

    if query.group_by == "month":
        labels = selected["month"].dt.strftime("%Y-%m")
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
    order = query.sort or ("by_name" if query.group_by == "month" else "largest_first")
    if order == "by_name":
        return by_name
    # Sorting is stable, so equal values stay in name order and results never flicker.
    return sorted(by_name, key=lambda group: group[1], reverse=order == "largest_first")


def _explain_empty(
    filtered: pd.DataFrame,
    matching: pd.DataFrame,
    query: Query,
    requested: DateRange,
    data: DateRange,
) -> EmptyResult:
    if filtered.empty:
        # Don't repeat the filter text: it comes from the model, so it isn't safe to echo.
        return EmptyResult(
            reason="no_match",
            message="None of your transactions match that category or merchant.",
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
