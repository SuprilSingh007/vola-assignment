"""The four chart tools that the assessment lists, and one for any other query.

Every number comes from `run_query`, so a chart can't disagree with the text next to it. Each
function takes one user's rows and returns the file it wrote plus the numbers it drew. When there
is nothing to draw it writes no file and explains why.
"""

import hashlib
import os
import tempfile
from datetime import date
from pathlib import Path
from typing import Literal

import pandas as pd
from matplotlib.figure import Figure
from pydantic import BaseModel, Field

from vola_pipeline import drawing
from vola_pipeline.arguments import CategoryText, MonthsText, ToolArguments
from vola_pipeline.operations import EmptyResult, Query, QueryResult, run_query
from vola_pipeline.periods import DateRange, in_words, last_n_months

MAX_MONTHS = 36
# What each chart compares: horizontal or slices first, then the measure.
AXES = {
    "monthly_spending_trend": ("month", "spending"),
    "category_breakdown": ("parent category", "share of spending"),
    "income_vs_expense": ("month", "income, spending and net savings"),
    "top_subcategories": ("subcategory or merchant", "spending"),
    "query": ("group", "value"),
}
ROLLING_MONTHS = 3
MAX_BARS = 15


class SpendingTrendArguments(ToolArguments):
    months: int = Field(default=6, ge=1, le=MAX_MONTHS, description="Months to look back.")
    category_filter: CategoryText | None = Field(
        default=None, description="Only this parent category, e.g. FOOD."
    )


class CategoryBreakdownArguments(ToolArguments):
    period: MonthsText = "last_3_months"
    top_n: int = Field(
        default=7,
        ge=1,
        le=len(drawing.PALETTE),  # one color per category, never repeated
        description="Categories to show. The rest are grouped as Other.",
    )


class IncomeVsExpenseArguments(ToolArguments):
    months: int = Field(default=6, ge=1, le=MAX_MONTHS, description="Months to look back.")
    show_net_line: bool = Field(default=True, description="Overlay net savings.")


class TopSubcategoriesArguments(ToolArguments):
    parent_category: CategoryText = Field(description="Parent category, e.g. FOOD.")
    period: MonthsText = "last_3_months"
    top_n: int = Field(default=5, ge=1, le=15, description="Number of bars.")


class ChartResult(BaseModel):
    chart: str
    path: str | None = None
    # Everything drawn, for the written answer and for checking it.
    data: dict[str, QueryResult]
    # Numbers worked out for the chart that no single query returns.
    derived: dict[str, float] = {}
    empty: EmptyResult | None = None


def plot_monthly_spending_trend(
    rows: pd.DataFrame, arguments: SpendingTrendArguments, *, today: date, output_dir: Path
) -> ChartResult:
    """Line chart of monthly spending with a 3-month rolling average."""
    name = "monthly_spending_trend"
    category = arguments.category_filter

    def by_month(months: int) -> QueryResult:
        query = Query(
            metric="spending",
            period=_months_back(months, today),
            group_by="month",
            parent_category=category,
        )
        return run_query(rows, query, today=today)

    spending = by_month(arguments.months)
    if spending.covered is None or spending.empty is not None:
        return ChartResult(chart=name, data={"spending": spending}, empty=spending.empty)

    # Look further back, so the average is right from the first month shown.
    averages = _rolling_average(by_month(arguments.months + ROLLING_MONTHS - 1))
    months = [row.group for row in spending.rows]
    figure = drawing.trend_figure(
        "Monthly spending"
        if category is None
        else f"Monthly {_readable(category).lower()} spending",
        in_words(spending.covered),
        [_month_label(month) for month in months],
        [row.value for row in spending.rows],
        [averages.get(month) for month in months],
    )
    return ChartResult(
        chart=name,
        path=_save(figure, rows, output_dir, name, spending.covered, category),
        data={"spending": spending},
        derived={
            f"3-month average {month}": averages[month] for month in months if month in averages
        },
    )


def plot_category_breakdown(
    rows: pd.DataFrame, arguments: CategoryBreakdownArguments, *, today: date, output_dir: Path
) -> ChartResult:
    """Donut chart of spending by parent category."""
    name = "category_breakdown"
    query = Query(
        metric="spending",
        period=arguments.period,
        group_by="parent_category",
        top_n=arguments.top_n,
    )
    spending = run_query(rows, query, today=today)
    if spending.covered is None or spending.overall is None:
        return ChartResult(chart=name, data={"spending": spending}, empty=spending.empty)

    colors = _category_colors(rows, [row.group for row in spending.rows], today)
    slices = [(_readable(row.group), row.value, colors[row.group]) for row in spending.rows]
    derived: dict[str, float] = {}
    other = spending.overall - sum(row.value for row in spending.rows)
    if other > 0:
        slices.append(("Other", other, drawing.OTHER))
        # Named, or the model lists these categories and then "other" on top of them.
        shown = {row.group for row in spending.rows}
        everything = run_query(rows, query.model_copy(update={"top_n": None}), today=today)
        left_out = [row.group for row in everything.rows if row.group not in shown]
        derived[f"Other: {', '.join(left_out)} together"] = other
    figure = drawing.donut_figure(
        "Spending by category", in_words(spending.covered), slices, spending.overall
    )
    option = _unless_default(arguments, "top_n", f"top{arguments.top_n}")
    return ChartResult(
        chart=name,
        path=_save(figure, rows, output_dir, name, spending.covered, option),
        data={"spending": spending},
        derived=derived,
    )


def plot_income_vs_expense(
    rows: pd.DataFrame, arguments: IncomeVsExpenseArguments, *, today: date, output_dir: Path
) -> ChartResult:
    """Monthly income and expense bars with a net savings line."""
    name = "income_vs_expense"
    period = _months_back(arguments.months, today)
    income, spending, net = (
        run_query(rows, Query(metric=metric, period=period, group_by="month"), today=today)
        for metric in ("income", "spending", "net")
    )
    data = {"income": income, "spending": spending, "net": net}
    # Net covers every transaction, so it is only empty when there is nothing at all.
    if net.covered is None or net.empty is not None:
        return ChartResult(chart=name, data=data, empty=net.empty)

    months = [row.group for row in net.rows]
    figure = drawing.income_expense_figure(
        "Income vs. expenses",
        in_words(net.covered),
        [_month_label(month) for month in months],
        _values(income, months),
        _values(spending, months),
        _values(net, months) if arguments.show_net_line else None,
    )
    option = _unless_default(arguments, "show_net_line", "no_net")
    return ChartResult(
        chart=name,
        path=_save(figure, rows, output_dir, name, net.covered, option),
        data=data,
    )


def plot_top_subcategories(
    rows: pd.DataFrame, arguments: TopSubcategoriesArguments, *, today: date, output_dir: Path
) -> ChartResult:
    """Ranked bars inside one parent category.

    Shows subcategories, or merchants when the category only has one subcategory, since a chart
    with a single bar says nothing.
    """
    name = "top_subcategories"
    category = arguments.parent_category

    def split_by(kind: Literal["subcategory", "merchant"]) -> QueryResult:
        query = Query(
            metric="spending",
            period=arguments.period,
            group_by=kind,
            parent_category=category,
            top_n=arguments.top_n,
        )
        return run_query(rows, query, today=today)

    kind = "subcategory"
    spending = split_by("subcategory")
    if spending.covered is None or spending.overall is None:
        return ChartResult(chart=name, data={"spending": spending}, empty=spending.empty)
    if len(spending.rows) + spending.groups_left_out == 1:
        kind = "merchant"
        spending = split_by("merchant")
    covered, overall = spending.covered, spending.overall
    if covered is None or overall is None:  # can't happen: the same rows, split differently
        raise RuntimeError("splitting by merchant lost the transactions")

    suffix = f"_{category}"
    bars = [
        (
            row.group if kind == "merchant" else _readable(row.group.removesuffix(suffix)),
            row.value,
        )
        for row in spending.rows
    ]
    shown, total = len(bars), len(bars) + spending.groups_left_out
    scope = f"  ·  top {shown} of {total}" if total > shown else ""
    figure = drawing.ranked_bars_figure(
        f"{_readable(category)} spending by {kind}",
        f"{in_words(covered)}  ·  {drawing.money(overall)} in total{scope}",
        bars,
    )
    option = _unless_default(arguments, "top_n", f"top{arguments.top_n}")
    return ChartResult(
        chart=name,
        path=_save(figure, rows, output_dir, name, covered, category, option),
        data={"spending": spending},
    )


def plot_query(rows: pd.DataFrame, query: Query, *, today: date, output_dir: Path) -> ChartResult:
    """A chart of any grouped query, for questions that the four charts above don't cover."""
    name = "query"
    if query.group_by is None:
        raise ValueError("a chart needs a query with groups")
    by_month = query.group_by == "month"
    if query.group_by == "day_of_week" and query.sort is None:
        query = query.model_copy(update={"sort": "by_name"})  # Monday to Sunday
    if not by_month:
        query = query.model_copy(update={"top_n": min(query.top_n or MAX_BARS, MAX_BARS)})
    result = run_query(rows, query, today=today)
    if result.covered is None or result.empty is not None:
        return ChartResult(chart=name, data={"result": result}, empty=result.empty)

    readable = query.group_by in ("parent_category", "subcategory")
    bars = [
        (
            _month_label(row.group)
            if by_month
            else _readable(row.group)
            if readable
            else row.group,
            row.value,
        )
        for row in result.rows
    ]
    draw = drawing.columns_figure if by_month else drawing.ranked_bars_figure
    shown = [in_words(result.covered, exact=query.has_exact_days), *_filters_in_words(query)]
    if result.groups_left_out:
        shown.append(f"{len(bars)} of {len(bars) + result.groups_left_out}")
    figure = draw(
        _query_title(query), "  ·  ".join(shown), bars, dollars=query.aggregate != "count"
    )
    # The filters can hold a merchant's name, which may not be in a file name. A fingerprint of the
    # query still gives every different chart its own file.
    fingerprint = hashlib.sha256(query.model_dump_json().encode()).hexdigest()[:8]
    return ChartResult(
        chart=name,
        path=_save(
            figure, rows, output_dir, name, result.covered, f"by_{query.group_by}", fingerprint
        ),
        data={"result": result},
    )


def _query_title(query: Query) -> str:
    measure = {
        "total": "",
        "count": "number of transactions: ",
        "average": "average ",
        "median": "median ",
        "monthly_average": "average monthly ",
    }[query.aggregate]
    categories = " and ".join(map(_readable, query.categories)).lower()
    about = " ".join(filter(None, [categories, query.metric]))
    group = (query.group_by or "").removeprefix("parent_").replace("_", " ")
    title = f"{measure}{about} by {group}"
    return title[0].upper() + title[1:]


def _filters_in_words(query: Query) -> list[str]:
    filters = [query.merchant, query.days and f"{query.days} only"]
    if query.min_amount is not None:
        filters.append(f"{drawing.money(query.min_amount)} or more")
    if query.max_amount is not None:
        filters.append(f"{drawing.money(query.max_amount)} or less")
    return [each for each in filters if each]


def _months_back(months: int, today: date) -> str:
    start = last_n_months(months, today).start
    return f"{start:%Y-%m}/{today:%Y-%m}"


def _values(result: QueryResult, months: list[str]) -> list[float]:
    """Values in month order. A user without any income has no rows there, so those are 0."""
    by_month = {row.group: row.value for row in result.rows}
    return [by_month.get(month, 0) for month in months]


def _rolling_average(result: QueryResult) -> dict[str, float]:
    """Average of each month and the two before it. Months without two before them are left out."""
    window = ROLLING_MONTHS
    return {
        result.rows[i].group: round(
            sum(row.value for row in result.rows[i - window + 1 : i + 1]) / window, 2
        )
        for i in range(window - 1, len(result.rows))
    }


def _category_colors(rows: pd.DataFrame, shown: list[str], today: date) -> dict[str, str]:
    """Give each category the same color in every period.

    Colors follow the user's all-time ranking. A category beyond the palette takes a color that
    nothing else in this chart uses.
    """
    everything = Query(metric="spending", period="all", group_by="parent_category")
    ranking = [row.group for row in run_query(rows, everything, today=today).rows]
    fixed = dict(zip(ranking, drawing.PALETTE, strict=False))
    colors = {category: fixed[category] for category in shown if category in fixed}
    spare = (color for color in drawing.PALETTE if color not in colors.values())
    return {category: colors.get(category) or next(spare) for category in shown}


def _readable(code: str) -> str:
    return code.replace("_", " ").capitalize()


def _month_label(month: str) -> str:
    return f"{date.fromisoformat(month + '-01'):%b %Y}"


def _unless_default(arguments: ToolArguments, field: str, text: str) -> str | None:
    default = type(arguments).model_fields[field].default
    return None if getattr(arguments, field) == default else text


def _save(
    figure: Figure,
    rows: pd.DataFrame,
    output_dir: Path,
    chart: str,
    period: DateRange,
    *options: str | None,
) -> str:
    """Write the PNG and return its path.

    The name starts with the user_id (checked on load) and never holds a user or merchant name.
    The same chart always gets the same name, and different options get different names.
    """
    first, last = f"{period.start:%Y-%m}", f"{period.end:%Y-%m}"
    parts = [rows["user_id"].iloc[0], chart, *(option for option in options if option), first]
    if last != first:
        parts.append(last)
    path = output_dir / ("_".join(parts) + ".png")

    output_dir.mkdir(parents=True, exist_ok=True)
    # Written aside and then moved into place, so nobody can open a half-written image.
    handle, temporary = tempfile.mkstemp(dir=output_dir, suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as file:
            figure.savefig(file, format="png")
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise
    return str(path) if path.is_absolute() else f"./{path.as_posix()}"
