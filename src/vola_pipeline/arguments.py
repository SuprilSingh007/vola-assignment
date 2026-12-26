"""Shared building blocks for the arguments a model passes to a tool."""

import re
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from vola_pipeline.periods import DateRange, parse_period


class ToolArguments(BaseModel):
    """Base for every tool's arguments: unknown fields are errors, blank ones count as not given."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    @model_validator(mode="before")
    @classmethod
    def _treat_blank_as_not_given(cls, data: Any) -> Any:
        # Models often send "" or null for options they don't need.
        if isinstance(data, dict):
            return {key: value for key, value in data.items() if value not in (None, "")}
        return data


def _check_period(value: str) -> str:
    parse_period(value)
    return value


def _check_months(value: str) -> str:
    period = parse_period(value)
    if isinstance(period, DateRange) and not period.is_whole_months:
        raise ValueError("a chart needs whole months, such as 2025-11")
    return value


def _normalize_category(value: str) -> str:
    return re.sub(r"\s+", "_", value.strip()).upper()


MONTHS = (
    "last_month, last_3_months, last_6_months, all, one month as YYYY-MM, "
    "or a run of months as YYYY-MM/YYYY-MM"
)
MonthsText = Annotated[str, AfterValidator(_check_months), Field(description=f"{MONTHS}.")]
PeriodText = Annotated[
    str,
    AfterValidator(_check_period),
    Field(description=f"{MONTHS}. Exact days: YYYY-MM-DD or YYYY-MM-DD/YYYY-MM-DD."),
]
CategoryText = Annotated[str, AfterValidator(_normalize_category), Field(max_length=100)]
Categories = CategoryText | Annotated[list[CategoryText], Field(min_length=1, max_length=20)]
