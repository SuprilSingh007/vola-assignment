"""Drawing only. These functions receive finished numbers and return a figure.

They use matplotlib's `Figure` directly instead of `pyplot`. pyplot keeps every figure in shared
global state, which leaks memory in a long-running service and isn't safe across threads.
"""

from collections.abc import Sequence
from typing import Any

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

INK, MUTED, GRID, BASELINE, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"

# Neighbors in this order stay distinguishable with common forms of color blindness.
PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
OTHER = "#9c9c9c"
BLUE, ORANGE = PALETTE[0], PALETTE[1]
# This green is dark on purpose: a brighter one looks the same as the red to color-blind readers.
INCOME, EXPENSE, NET = "#008a17", "#ec4647", BLUE


def money(value: float) -> str:
    return f"{'-' if round(value) < 0 else ''}${abs(value):,.0f}"


def trend_figure(
    title: str,
    subtitle: str,
    months: Sequence[str],
    totals: Sequence[float],
    averages: Sequence[float | None],
) -> Figure:
    figure, axes = _canvas(title, subtitle)
    x = range(len(months))
    # Missing averages are NaN, which matplotlib shows as a gap.
    average_line = [float("nan") if value is None else value for value in averages]
    axes.plot(x, totals, color=BLUE, label="Monthly spending", **_LINE)
    if any(value is not None for value in averages):  # otherwise the legend names a missing line
        axes.plot(x, average_line, color=ORANGE, label="3-month average", **_LINE)
    last = len(months) - 1
    peak = max(x, key=lambda i: totals[i])
    if peak != last:
        axes.annotate(_plain(money(totals[peak])), (peak, totals[peak]), (0, 9), **_VALUE_LABEL)
    _label_end(axes, last, totals[last])
    _month_axis(axes, months)
    axes.set_ylim(0, max(*totals, *(value or 0 for value in averages), 1) * 1.15)
    _legend(axes)
    return figure


def income_expense_figure(
    title: str,
    subtitle: str,
    months: Sequence[str],
    income: Sequence[float],
    expense: Sequence[float],
    net: Sequence[float] | None,
) -> Figure:
    figure, axes = _canvas(title, subtitle)
    x = range(len(months))
    width = 0.32
    bars: dict[str, Any] = {"width": width, "edgecolor": SURFACE, "linewidth": 1.5, "zorder": 2}
    axes.bar([i - width / 2 for i in x], income, color=INCOME, label="Income", **bars)
    axes.bar([i + width / 2 for i in x], expense, color=EXPENSE, label="Expenses", **bars)
    if net is not None:
        axes.plot(x, net, color=NET, label="Net savings", **_LINE)
        _label_end(axes, len(months) - 1 + width, net[-1])  # clear of the last red bar
    axes.spines["bottom"].set_visible(False)  # the line at $0 replaces it, as net can be negative
    axes.axhline(0, color=BASELINE, linewidth=1, zorder=1)
    _month_axis(axes, months)
    axes.margins(y=0.12)
    spare = max(0, 4 - len(months)) / 2  # keeps the bars slim when there are only a few months
    axes.set_xlim(-0.5 - spare, len(months) - 0.5 + spare)
    _legend(axes)
    return figure


def donut_figure(
    title: str, subtitle: str, slices: Sequence[tuple[str, float, str]], total: float
) -> Figure:
    """`slices` holds (name, value, color), in drawing order."""
    figure, axes = _canvas(title, subtitle)
    values = [value for _, value, _ in slices]
    wedges, *_ = axes.pie(
        values,
        colors=[color for _, _, color in slices],
        startangle=90,
        counterclock=False,
        wedgeprops={"width": 0.36, "edgecolor": SURFACE, "linewidth": 2},
    )
    axes.text(0, 0.06, money(total), ha="center", va="center", fontsize=20, weight="bold")
    axes.text(0, -0.16, "total spent", ha="center", va="center", fontsize=10, color=MUTED)
    # Every slice is named with its amount and share, so nothing depends on color alone.
    labels = [f"{name}   {money(value)}   {value / total:.0%}" for name, value, _ in slices]
    axes.legend(
        wedges,
        [_plain(label) for label in labels],
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        frameon=False,
        labelspacing=0.9,
        handlelength=1,
        handleheight=1,
        fontsize=10.5,
    )
    axes.set_aspect("equal", anchor="W")
    return figure


def columns_figure(
    title: str, subtitle: str, columns: Sequence[tuple[str, float]], *, dollars: bool = True
) -> Figure:
    """Upright bars, for a value in every month."""
    figure, axes = _canvas(title, subtitle)
    names, values = [name for name, _ in columns], [value for _, value in columns]
    drawn = axes.bar(range(len(values)), values, width=0.55, color=BLUE, zorder=2)
    if len(values) <= 12:  # with more, the labels would overlap
        axes.bar_label(drawn, [_plain(_label(value, dollars)) for value in values], padding=4)
    _month_axis(axes, names)
    if not dollars:
        axes.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    axes.axhline(0, color=BASELINE, linewidth=1)
    axes.margins(y=0.12)
    return figure


def _label(value: float, dollars: bool) -> str:
    return money(value) if dollars else f"{value:,.0f}"


def ranked_bars_figure(
    title: str, subtitle: str, bars: Sequence[tuple[str, float]], *, dollars: bool = True
) -> Figure:
    figure, axes = _canvas(title, subtitle)
    y = range(len(bars))
    drawn = axes.barh(y, [value for _, value in bars], height=0.4, color=BLUE, zorder=2)
    axes.bar_label(
        drawn, [_plain(_label(value, dollars)) for _, value in bars], padding=6, color=INK
    )
    axes.set_yticks(y, [_plain(name) for name, _ in bars])
    axes.set_ylim(max(len(bars), 3) - 0.5, -0.5)  # largest on top; a lone bar stays thin
    axes.margins(x=0.12)
    axes.xaxis.set_visible(False)  # every bar carries its value
    axes.spines["bottom"].set_visible(False)
    axes.spines["left"].set_visible(True)
    return figure


_LINE: dict[str, Any] = {
    "linewidth": 2,
    "marker": "o",
    "markersize": 8,
    "markeredgecolor": SURFACE,
    "markeredgewidth": 1.5,
    "solid_capstyle": "round",
    "zorder": 3,
    "clip_on": False,  # keep dots at $0 whole
}


_VALUE_LABEL: dict[str, Any] = {
    "textcoords": "offset points",
    "ha": "center",
    "va": "bottom",
    "color": INK,
    "fontsize": 10,
    "weight": "bold",
    "zorder": 4,
}


def _canvas(title: str, subtitle: str) -> tuple[Figure, Axes]:
    figure = Figure(figsize=(8, 4.8), dpi=150, facecolor=SURFACE, layout="constrained")
    figure.get_layout_engine().set(w_pad=0.2, h_pad=0.2)  # type: ignore[union-attr, call-arg]
    axes = figure.add_subplot()
    axes.set_title(_plain(title), loc="left", fontsize=14, weight="bold", color=INK, pad=28)
    axes.annotate(
        _plain(subtitle),
        xy=(0, 1),
        xytext=(0, 12),
        xycoords="axes fraction",
        textcoords="offset points",
        fontsize=10.5,
        color=MUTED,
    )
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines[["bottom", "left"]].set_color(BASELINE)
    axes.tick_params(length=0, labelcolor=MUTED)
    return figure, axes


def _month_axis(axes: Axes, months: Sequence[str]) -> None:
    step = -(-len(months) // 8)  # at most 8 labels, so they never overlap
    ticks = range(0, len(months), step)
    axes.set_xticks(ticks, [months[i] for i in ticks])
    axes.tick_params(axis="x", pad=9)  # room for a dot sitting on $0
    axes.yaxis.set_major_formatter(FuncFormatter(lambda value, _: _plain(money(value))))
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)


def _label_end(axes: Axes, x: float, value: float) -> None:
    """Write the latest value in the right margin, where no line or bar can run through it."""
    style: dict[str, Any] = _VALUE_LABEL | {"ha": "left", "va": "center"}
    axes.annotate(_plain(money(value)), (x, value), (10, 0), **style)


def _legend(axes: Axes) -> None:
    axes.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.1),
        ncols=3,
        frameon=False,
        labelcolor=MUTED,
    )


def _plain(text: str) -> str:
    """Stop matplotlib from reading text between two dollar signs as a math formula."""
    return text.replace("$", r"\$")
