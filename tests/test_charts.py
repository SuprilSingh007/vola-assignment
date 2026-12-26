import warnings
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, get_args

import pandas as pd
import pytest
from pydantic import ValidationError

from tests.helpers import JOSE, MARCUS, SARAH, TODAY, WORKBOOK, make_rows
from vola_pipeline import drawing
from vola_pipeline.arguments import ToolArguments
from vola_pipeline.charts import (
    MAX_BARS,
    MAX_MONTHS,
    CategoryBreakdownArguments,
    ChartResult,
    IncomeVsExpenseArguments,
    SpendingTrendArguments,
    TopSubcategoriesArguments,
    plot_category_breakdown,
    plot_income_vs_expense,
    plot_monthly_spending_trend,
    plot_query,
    plot_top_subcategories,
)
from vola_pipeline.data import load_transactions
from vola_pipeline.operations import GroupBy, Query, run_query

ROWS = make_rows(
    ("2025-08-05", 300, "GROCERIES_FOOD", "Trader Joe's"),
    ("2025-09-05", 60, "COFFEE_FOOD", "Peet's Coffee"),
    ("2025-10-01", -1000, "SALARY_INCOME", "Employer"),
    ("2025-10-02", 30, "FASTFOOD_FOOD", "Wendy's"),
    ("2025-11-02", 90, "SUPPLIES_PETS", "Chewy"),
    ("2025-11-03", 10, "SUPPLIES_PETS", "Petco"),
    ("2025-12-10", 200, "FUEL_TRANSPORT", "BP"),
)
OUTPUT = Path("output")  # every test runs in its own temporary folder


def trend(rows: pd.DataFrame = ROWS, **arguments: Any) -> ChartResult:
    return plot_monthly_spending_trend(
        rows, SpendingTrendArguments(**arguments), today=TODAY, output_dir=OUTPUT
    )


def breakdown(rows: pd.DataFrame = ROWS, **arguments: Any) -> ChartResult:
    return plot_category_breakdown(
        rows, CategoryBreakdownArguments(**arguments), today=TODAY, output_dir=OUTPUT
    )


def income(rows: pd.DataFrame = ROWS, **arguments: Any) -> ChartResult:
    return plot_income_vs_expense(
        rows, IncomeVsExpenseArguments(**arguments), today=TODAY, output_dir=OUTPUT
    )


def subcategories(rows: pd.DataFrame = ROWS, **arguments: Any) -> ChartResult:
    return plot_top_subcategories(
        rows, TopSubcategoriesArguments(**arguments), today=TODAY, output_dir=OUTPUT
    )


@pytest.fixture
def drawn(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    """Records what each chart asks to have drawn, while still drawing it."""
    calls: list[tuple[Any, ...]] = []

    def spy_on(name: str) -> None:
        original = getattr(drawing, name)

        def record(*args: Any) -> Any:
            calls.append(args)
            return original(*args)

        monkeypatch.setattr(drawing, name, record)

    for name in ("trend_figure", "donut_figure", "income_expense_figure", "ranked_bars_figure"):
        spy_on(name)
    return calls


# --- Files ---


def test_file_name_matches_the_example_in_the_spec() -> None:
    rows = load_transactions(WORKBOOK)

    result = breakdown(rows[rows["user_id"] == JOSE], period="last_month")

    assert result.path == "./output/usr_a1b2c3d4_category_breakdown_2025-11.png"
    assert Path(result.path).read_bytes().startswith(b"\x89PNG")


def test_different_options_do_not_overwrite_each_other() -> None:
    paths = [
        trend().path,
        trend(category_filter="FOOD").path,
        trend(months=3).path,
        breakdown().path,
        breakdown(top_n=2).path,
        income().path,
        income(show_net_line=False).path,
        subcategories(parent_category="FOOD", period="all").path,
        subcategories(parent_category="PETS", period="all").path,
    ]

    assert len(set(paths)) == len(paths)
    assert len(list(OUTPUT.iterdir())) == len(paths)  # and no temporary files are left behind


def test_names_never_appear_in_file_names() -> None:
    paths = [trend().path, subcategories(parent_category="PETS", period="all").path]

    for path in paths:
        assert path is not None
        assert not any(name in path.lower() for name in ("ada", "chewy", "petco"))


def test_a_failed_save_leaves_nothing_behind(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("vola_pipeline.charts.os.replace", fail)

    with pytest.raises(OSError, match="disk full"):
        trend()
    assert list(OUTPUT.iterdir()) == []


def test_charts_can_be_drawn_at_the_same_time() -> None:
    with ThreadPoolExecutor(8) as pool:
        paths = {pool.submit(chart).result().path for chart in [trend, breakdown, income] * 8}

    assert len(paths) == 3
    assert all(path and Path(path).read_bytes().endswith(b"IEND\xaeB`\x82") for path in paths)


# --- Spending trend ---


def test_average_uses_months_before_the_chart_starts(drawn: list[tuple[Any, ...]]) -> None:
    result = trend(months=3)

    _, _, months, totals, averages = drawn[0]
    assert months == ["Oct 2025", "Nov 2025", "Dec 2025"]
    assert totals == [30, 100, 200]
    assert averages == [130.0, 63.33, 110.0]  # October averages August, September and October
    assert result.derived["3-month average 2025-10"] == 130.0


def test_average_has_a_gap_until_there_are_three_months(drawn: list[tuple[Any, ...]]) -> None:
    result = trend(months=12)

    _, subtitle, months, _, averages = drawn[0]
    assert months[0] == "Aug 2025"  # not eight made-up months of $0
    assert subtitle == "August to December 2025"
    assert averages[:3] == [None, None, 130.0]
    assert "3-month average 2025-08" not in result.derived


def test_category_with_nothing_in_the_window_is_empty_even_if_it_had_spending_before() -> None:
    result = trend(months=1, category_filter="food")

    assert result.path is None
    assert result.empty is not None
    assert result.empty.suggested_period == "2025-10"


# --- Category breakdown ---


def test_small_categories_are_grouped_as_other(drawn: list[tuple[Any, ...]]) -> None:
    result = breakdown(period="all", top_n=1)

    _, _, slices, total = drawn[0]
    assert [(name, value) for name, value, _ in slices] == [("Food", 390), ("Other", 300)]
    assert total == 690
    assert result.derived == {"Other: TRANSPORT, PETS together": 300}


def test_no_other_slice_when_everything_is_shown(drawn: list[tuple[Any, ...]]) -> None:
    breakdown(period="all")

    assert "Other" not in [name for name, _, _ in drawn[0][2]]


def test_a_category_keeps_its_color_across_periods(drawn: list[tuple[Any, ...]]) -> None:
    breakdown(period="all")
    breakdown(period="last_month")
    breakdown(period="2025-12")

    everything, november, december = ({name: color for name, _, color in call[2]} for call in drawn)
    assert november == {"Pets": everything["Pets"]}
    assert december == {"Transport": everything["Transport"]}


def test_colors_are_never_repeated_with_more_categories_than_colors(
    drawn: list[tuple[Any, ...]],
) -> None:
    # Ten categories. The two smallest overall are the only ones with spending in December.
    rows = make_rows(
        *[("2025-11-01", 1000 - i, f"X_CAT{i}", "Shop") for i in range(8)],
        *[("2025-12-01", 10 - i, f"X_CAT{i}", "Shop") for i in range(8, 10)],
        ("2025-12-01", 1, "X_CAT0", "Shop"),
    )

    breakdown(rows, period="2025-12")

    colors = [color for _, _, color in drawn[0][2]]
    assert len(set(colors)) == 3


# --- Income vs. expense ---


def test_income_expense_and_net_line_up_by_month(drawn: list[tuple[Any, ...]]) -> None:
    income(months=3)

    _, _, months, earned, spent, net = drawn[0]
    assert months == ["Oct 2025", "Nov 2025", "Dec 2025"]
    assert earned == [1000, 0, 0]
    assert spent == [30, 100, 200]
    assert net == [970, -100, -200]


def test_net_line_can_be_hidden(drawn: list[tuple[Any, ...]]) -> None:
    result = income(show_net_line=False)

    assert drawn[0][5] is None
    assert result.data["net"].overall == 310  # still available to the written answer


def test_no_income_at_all_still_draws_expenses(drawn: list[tuple[Any, ...]]) -> None:
    result = income(ROWS[ROWS["income"] == 0], months=2)

    assert result.path is not None
    assert drawn[0][3] == [0, 0]
    assert drawn[0][4] == [100, 200]


# --- Top subcategories ---


def test_subcategories_are_ranked(drawn: list[tuple[Any, ...]]) -> None:
    subcategories(parent_category="food", period="all", top_n=2)

    title, subtitle, bars = drawn[0]
    assert title == "Food spending by subcategory"
    assert subtitle == "August to December 2025  ·  $390 in total  ·  top 2 of 3"
    assert bars == [("Groceries", 300), ("Coffee", 60)]


def test_single_subcategory_is_split_by_merchant(drawn: list[tuple[Any, ...]]) -> None:
    subcategories(parent_category="PETS")

    title, _, bars = drawn[0]
    assert title == "Pets spending by merchant"
    assert bars == [("Chewy", 90), ("Petco", 10)]


def test_top_1_of_several_subcategories_is_not_mistaken_for_a_single_one(
    drawn: list[tuple[Any, ...]],
) -> None:
    subcategories(parent_category="FOOD", period="all", top_n=1)

    assert drawn[0][2] == [("Groceries", 300)]


# --- Nothing to draw ---


@pytest.mark.parametrize(
    ("draw", "reason"),
    [
        (lambda: breakdown(period="2025-03"), "before_data"),
        (lambda: subcategories(parent_category="FOOD", period="last_month"), "none_in_period"),
        (lambda: subcategories(parent_category="INCOME"), "wrong_metric"),
        (lambda: subcategories(parent_category="../../etc/passwd"), "no_match"),
        (lambda: trend(category_filter="YACHTS"), "no_match"),
        (lambda: income(ROWS[ROWS["month"] < "2025-09-01"], months=2), "none_in_period"),
    ],
)
def test_empty_charts_explain_themselves_and_write_no_file(
    draw: Callable[[], ChartResult], reason: str
) -> None:
    result = draw()

    assert result.path is None
    assert result.empty is not None
    assert result.empty.reason == reason
    assert not OUTPUT.exists()


# --- Arguments ---


@pytest.mark.parametrize(
    ("model", "bad"),
    [
        (SpendingTrendArguments, {"months": 0}),
        (SpendingTrendArguments, {"months": MAX_MONTHS + 1}),
        (SpendingTrendArguments, {"output_dir": "/etc"}),
        (CategoryBreakdownArguments, {"period": "yesterday"}),
        (CategoryBreakdownArguments, {"top_n": len(drawing.PALETTE) + 1}),
        (IncomeVsExpenseArguments, {"show_net_line": "sometimes"}),
        (TopSubcategoriesArguments, {}),
        (TopSubcategoriesArguments, {"parent_category": ""}),
    ],
)
def test_bad_arguments_are_rejected(model: type[ToolArguments], bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        model(**bad)


def test_defaults_match_the_spec() -> None:
    assert SpendingTrendArguments().model_dump() == {"months": 6, "category_filter": None}
    assert CategoryBreakdownArguments().model_dump() == {"period": "last_3_months", "top_n": 7}
    assert IncomeVsExpenseArguments().model_dump() == {"months": 6, "show_net_line": True}
    assert TopSubcategoriesArguments(parent_category="FOOD").model_dump() == {
        "parent_category": "FOOD",
        "period": "last_3_months",
        "top_n": 5,
    }


# --- Drawing ---


@pytest.mark.parametrize(
    ("value", "text"), [(1234.5, "$1,234"), (0, "$0"), (-967, "-$967"), (-0.4, "$0")]
)
def test_money(value: float, text: str) -> None:
    assert drawing.money(value) == text


@pytest.mark.parametrize(("count", "labels"), [(1, 1), (8, 8), (9, 5), (36, 8)])
def test_month_labels_are_thinned_out_before_they_overlap(count: int, labels: int) -> None:
    months = [f"Month {i}" for i in range(count)]

    figure = drawing.trend_figure("", "", months, [1] * count, [None] * count)

    assert len(figure.axes[0].get_xticks()) == labels


def test_legend_does_not_name_an_average_that_is_not_drawn() -> None:
    def legend(averages: list[float | None]) -> list[str]:
        axes = drawing.trend_figure("", "", ["Nov", "Dec"], [1, 2], averages).axes[0]
        return [line.get_label() for line in axes.lines]

    assert legend([None, None]) == ["Monthly spending"]
    assert legend([None, 1.5]) == ["Monthly spending", "3-month average"]


def test_one_month_does_not_become_one_giant_bar() -> None:
    axes = drawing.income_expense_figure("", "", ["Dec"], [5], [6], None).axes[0]

    left, right = axes.get_xlim()
    assert axes.patches[0].get_width() < (right - left) / 10


def test_dollar_signs_in_names_are_not_read_as_formulas() -> None:
    rows = make_rows(
        ("2025-12-01", 5, "TOYS_FUN", r"$\frac{$"),
        ("2025-12-01", 9, "TOYS_FUN", "A$AP $hop"),
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert subcategories(rows, parent_category="FUN").path is not None


@pytest.mark.parametrize("user_id", [JOSE, SARAH, MARCUS])
def test_every_chart_renders_for_every_real_user(user_id: str) -> None:
    rows = load_transactions(WORKBOOK)
    rows = rows[rows["user_id"] == user_id]

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # layout and font problems only show up as warnings
        results = [
            trend(rows, months=MAX_MONTHS),
            breakdown(rows),
            income(rows),
            subcategories(rows, parent_category="FOOD"),
        ]

    assert all(result.path and Path(result.path).stat().st_size > 10_000 for result in results)
    assert all(result.path and f"/{user_id}_" in result.path for result in results)


@pytest.mark.parametrize("arguments", [CategoryBreakdownArguments, TopSubcategoriesArguments])
def test_charts_need_whole_months(arguments: type[ToolArguments]) -> None:
    given = {"parent_category": "FOOD"} if arguments is TopSubcategoriesArguments else {}

    assert arguments.model_validate({**given, "period": "2025-10/2025-11"})
    with pytest.raises(ValidationError, match="whole months"):
        arguments.model_validate({**given, "period": "2025-11-10/2025-11-20"})


# --- A chart of any query ---


def chart_of(rows: pd.DataFrame = ROWS, **query: Any) -> ChartResult:
    given = Query(**{"metric": "spending", "period": "all"} | query)
    return plot_query(rows, given, today=TODAY, output_dir=OUTPUT)


@pytest.mark.parametrize("aggregate", ["total", "count", "average", "median"])
@pytest.mark.parametrize("group_by", [each for each in get_args(GroupBy) if each != "transaction"])
def test_every_kind_of_query_can_be_drawn(group_by: str, aggregate: str) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = chart_of(group_by=group_by, aggregate=aggregate)

    assert result.path is not None
    assert Path(result.path).stat().st_size > 5_000
    assert result.data["result"] == run_query(
        ROWS, result.data["result"].query, today=TODAY
    )  # the picture and the text use the same numbers


def test_negative_months_can_be_drawn() -> None:
    assert chart_of(metric="net", group_by="month").path is not None


def test_different_queries_never_share_a_file() -> None:
    queries: list[dict[str, Any]] = [
        {"group_by": "merchant"},
        {"group_by": "merchant", "min_amount": 50},
        {"group_by": "merchant", "days": "weekends"},
        {"group_by": "merchant", "period": "2025-08-01/2025-12-30"},
        {"group_by": "merchant", "aggregate": "count"},
        {"group_by": "day_of_week"},
    ]
    paths = [chart_of(**query).path for query in queries]

    assert len(set(paths)) == len(paths)
    assert chart_of(**queries[0]).path == paths[0]  # the same query uses the same file


def test_a_merchant_filter_is_not_in_the_file_name() -> None:
    path = chart_of(group_by="month", merchant="Trader Joe's").path

    assert path is not None
    assert "trader" not in path.lower()


def test_the_title_and_subtitle_say_what_is_drawn(monkeypatch: pytest.MonkeyPatch) -> None:
    drawn: list[tuple[Any, ...]] = []
    original = drawing.ranked_bars_figure

    def spy(*arguments: Any, **options: Any) -> Any:
        drawn.append((*arguments, options))
        return original(*arguments, **options)

    monkeypatch.setattr(drawing, "ranked_bars_figure", spy)
    chart_of(group_by="day_of_week", aggregate="average", parent_category=["FOOD", "PETS"])
    chart_of(group_by="merchant", aggregate="count", min_amount=30, top_n=2, days="weekdays")

    assert drawn[0][0] == "Average food and pets spending by day of week"
    assert [name for name, _ in drawn[0][2]] == [
        "Monday",
        "Tuesday",
        "Thursday",
        "Friday",
        "Sunday",
    ]
    assert drawn[1][0] == "Number of transactions: spending by merchant"
    assert drawn[1][1] == "August to December 2025  ·  weekdays only  ·  $30 or more  ·  2 of 4"
    assert drawn[1][3] == {"dollars": False}


def test_a_long_list_is_cut() -> None:
    rows = make_rows(*[("2025-12-01", n, "GENERAL_SHOPPING", f"Shop {n}") for n in range(1, 40)])
    result = chart_of(rows, group_by="merchant", top_n=30).data["result"]

    assert len(result.rows) == MAX_BARS
    assert result.groups_left_out == 39 - MAX_BARS


def test_nothing_to_draw_is_explained() -> None:
    result = chart_of(group_by="merchant", min_amount=9999)

    assert result.path is None
    assert result.empty is not None
    assert not OUTPUT.exists()


def test_a_chart_needs_groups() -> None:
    with pytest.raises(ValueError, match="groups"):
        chart_of()
