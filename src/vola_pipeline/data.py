"""Loading and validating transactions.

`prepare_transactions` is the only way data enters the pipeline. It either returns a frame that
every later stage can trust or raises `DataValidationError`. It never guesses a value or drops a
row, because silently wrong totals are worse than a failed start. It only tidies: spaces around
text are trimmed and the time of day is removed from dates.

Error messages give column names and row positions, never cell values, so no names or merchants
can leak into logs through them.
"""

from datetime import date
from pathlib import Path

import pandas as pd
from pandas.api import types

from vola_pipeline.periods import DateRange

SHEET_NAME = "Transactions"

TEXT_COLUMNS = ["user_id", "user_name", "transaction_category_detail", "merchant_name"]
REQUIRED_COLUMNS = [
    "user_id",
    "user_name",
    "transaction_date",
    "transaction_amount",
    "transaction_category_detail",
    "merchant_name",
]

# user_id becomes part of chart file names, so "../" and similar must never get through.
USER_ID_PATTERN = r"[A-Za-z0-9_-]+"
# SUBCATEGORY_PARENT. The subcategory may contain underscores; the parent may not.
CATEGORY_PATTERN = r"[A-Z0-9][A-Z0-9_]*_[A-Z0-9]+"


class DataValidationError(ValueError):
    """The transaction data does not have the expected shape."""


def load_transactions(path: Path) -> pd.DataFrame:
    """Read the assessment workbook and return validated transactions."""
    # By default pandas reads text such as "NA" or "None" as missing. Only blank cells are.
    raw = pd.read_excel(path, sheet_name=SHEET_NAME, keep_default_na=False, na_values=[""])
    return prepare_transactions(raw)


def prepare_transactions(raw: pd.DataFrame) -> pd.DataFrame:
    """Validate `raw` and return a clean copy with derived columns. `raw` is not modified.

    Derived columns:
        parent_category, subcategory: the two halves of the category code.
        month: first day of the transaction's month.
        spending, income: the amount as a non-negative number in one column, 0 in the other.
            The source sign is confusing (negative is money in), so it is handled here once.
    """
    missing = [column for column in REQUIRED_COLUMNS if column not in raw.columns]
    if missing:
        raise DataValidationError(f"missing columns: {', '.join(missing)}")
    if raw.empty:
        raise DataValidationError("there are no transactions")

    # Selecting columns also drops any extra ones, so unexpected data can't travel further.
    df = raw[REQUIRED_COLUMNS].reset_index(drop=True)

    for column in REQUIRED_COLUMNS:
        _reject_rows(df[column].isna(), f"{column} is missing")
    _check_types(df)

    for column in TEXT_COLUMNS:
        df[column] = df[column].str.strip()
        _reject_rows(df[column] == "", f"{column} is blank")

    category = df["transaction_category_detail"]
    _reject_rows(~df["user_id"].str.fullmatch(USER_ID_PATTERN), "user_id has unsafe characters")
    _reject_rows(~category.str.fullmatch(CATEGORY_PATTERN), "category is not SUBCATEGORY_PARENT")
    names_per_user = df.groupby("user_id")["user_name"].transform("nunique")
    _reject_rows(names_per_user > 1, "user_id has more than one user_name")

    # Drop the time of day, otherwise 23:30 on the last day falls outside a range ending that day.
    df["transaction_date"] = df["transaction_date"].dt.normalize()
    df["month"] = df["transaction_date"].dt.to_period("M").dt.to_timestamp()
    parts = category.str.rsplit("_", n=1)
    df["subcategory"] = parts.str[0]
    df["parent_category"] = parts.str[1]
    df["spending"] = df["transaction_amount"].clip(lower=0)
    df["income"] = (-df["transaction_amount"]).clip(lower=0)
    return df


def date_range(transactions: pd.DataFrame) -> DateRange:
    """First to last transaction date.

    Over the whole dataset, `.end` is what the pipeline treats as "today". Over one user's rows,
    it is the period we can answer questions about.
    """
    if transactions.empty:
        raise ValueError("no transactions to take a date range from")
    dates = transactions["transaction_date"]
    return DateRange(_to_date(dates.min()), _to_date(dates.max()))


def _to_date(timestamp: pd.Timestamp) -> date:
    return timestamp.date()


def _check_types(df: pd.DataFrame) -> None:
    for column in TEXT_COLUMNS:
        if not types.is_string_dtype(df[column]):
            raise DataValidationError(f"{column} must contain only text")
    # Not converted for the caller: pandas would happily read the number 45000 as a day in 1970.
    if not types.is_datetime64_dtype(df["transaction_date"]):
        raise DataValidationError("transaction_date must be datetimes without a timezone")
    if not types.is_integer_dtype(df["transaction_amount"]):
        raise DataValidationError("transaction_amount must be whole numbers")
    if types.is_unsigned_integer_dtype(df["transaction_amount"]):
        raise DataValidationError("transaction_amount must be signed")


def _reject_rows(bad: pd.Series, problem: str) -> None:
    if bad.any():
        positions = bad.index[bad]
        shown = ", ".join(str(position) for position in positions[:5])
        more = ", ..." if len(positions) > 5 else ""
        raise DataValidationError(f"{problem} in {len(positions)} row(s): {shown}{more}")
