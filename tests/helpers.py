"""Data shared by several test files."""

from datetime import date
from pathlib import Path

import pandas as pd

from vola_pipeline.data import prepare_transactions

WORKBOOK = Path(__file__).parents[1] / "assessment_transaction_data.xlsx"
TODAY = date(2025, 12, 31)
JOSE, SARAH, MARCUS = "usr_a1b2c3d4", "usr_e5f6g7h8", "usr_i9j0k1l2"


def make_rows(*rows: tuple[str, int, str, str]) -> pd.DataFrame:
    """One user's prepared transactions from (date, amount, category, merchant)."""
    days, amounts, categories, merchants = zip(*rows, strict=True)
    return prepare_transactions(
        pd.DataFrame(
            {
                "user_id": "usr_1",
                "user_name": "Ada Test",
                "transaction_date": pd.to_datetime(list(days)),
                "transaction_amount": amounts,
                "transaction_category_detail": categories,
                "merchant_name": merchants,
            }
        )
    )


class Clock:
    """A clock that only moves when a test moves it."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now
