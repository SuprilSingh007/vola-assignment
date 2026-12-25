from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from vola_pipeline.data import (
    DataValidationError,
    date_range,
    load_transactions,
    prepare_transactions,
)
from vola_pipeline.periods import DateRange, calendar_month

WORKBOOK = Path(__file__).parents[1] / "assessment_transaction_data.xlsx"


def make_raw(**overrides: Any) -> pd.DataFrame:
    """Three valid rows. Each override replaces a whole column."""
    columns: dict[str, Any] = {
        "user_id": ["usr_1", "usr_1", "usr_2"],
        "user_name": ["Ada Test", "Ada Test", "Bo Test"],
        "transaction_date": pd.to_datetime(["2025-11-03", "2025-12-31", "2025-12-29"]),
        "transaction_amount": [40, -2500, 12],
        "transaction_category_detail": ["GROCERIES_FOOD", "SALARY_INCOME", "COFFEE_FOOD"],
        "merchant_name": ["Corner Shop", "Employer", "Cafe"],
    }
    return pd.DataFrame(columns | overrides)


# --- Derived columns ---


def test_sign_is_translated_into_spending_and_income() -> None:
    df = prepare_transactions(make_raw())

    assert df["spending"].tolist() == [40, 0, 12]
    assert df["income"].tolist() == [0, 2500, 0]


def test_direction_follows_the_sign_not_the_category() -> None:
    raw = make_raw(transaction_amount=[-40, -2500, 12])  # money back from a grocery shop

    df = prepare_transactions(raw)

    assert df["income"].tolist() == [40, 2500, 0]
    assert df["spending"].tolist() == [0, 0, 12]


def test_parent_is_the_text_after_the_last_underscore() -> None:
    raw = make_raw(transaction_category_detail=["FAST_CASUAL_FOOD", "SALARY_INCOME", "COFFEE_FOOD"])

    df = prepare_transactions(raw)

    assert df["parent_category"].tolist() == ["FOOD", "INCOME", "FOOD"]
    assert df["subcategory"].tolist() == ["FAST_CASUAL", "SALARY", "COFFEE"]


def test_month_is_the_first_day_of_the_month() -> None:
    df = prepare_transactions(make_raw())

    assert df["month"].dt.date.tolist() == [
        date(2025, 11, 1),
        date(2025, 12, 1),
        date(2025, 12, 1),
    ]


def test_time_of_day_is_dropped() -> None:
    late = pd.to_datetime(["2025-11-03 08:00", "2025-12-31 23:30", "2025-12-29 00:00"])

    df = prepare_transactions(make_raw(transaction_date=late))

    assert df["transaction_date"].tolist()[1] == pd.Timestamp("2025-12-31")


# --- What is left alone ---


def test_input_frame_is_not_modified() -> None:
    raw = make_raw(user_name=[" Ada Test ", "Ada Test", "Bo Test"])
    before = raw.copy(deep=True)

    prepare_transactions(raw)

    pd.testing.assert_frame_equal(raw, before)


def test_preparing_twice_changes_nothing() -> None:
    once = prepare_transactions(make_raw())

    pd.testing.assert_frame_equal(prepare_transactions(once), once)


def test_identical_rows_are_kept() -> None:
    """Two coffees at the same place on the same day are two purchases."""
    raw = make_raw()
    doubled = pd.concat([raw, raw])

    assert len(prepare_transactions(doubled)) == 6


def test_extra_columns_are_dropped() -> None:
    df = prepare_transactions(make_raw().assign(card_number="4111"))

    assert "card_number" not in df.columns


def test_surrounding_whitespace_does_not_create_a_second_user() -> None:
    df = prepare_transactions(make_raw(user_id=["usr_1", " usr_1 ", "usr_2"]))

    assert df["user_id"].unique().tolist() == ["usr_1", "usr_2"]


# --- Rejected input ---


@pytest.mark.parametrize("column", make_raw().columns)
def test_each_missing_column_is_named(column: str) -> None:
    with pytest.raises(DataValidationError, match=f"missing columns: {column}"):
        prepare_transactions(make_raw().drop(columns=column))


@pytest.mark.parametrize("column", make_raw().columns)
def test_each_column_rejects_missing_values(column: str) -> None:
    raw = make_raw()
    raw[column] = raw[column].where(raw.index != 1)

    with pytest.raises(DataValidationError, match=rf"{column} is missing in 1 row\(s\): 1"):
        prepare_transactions(raw)


def test_empty_data_is_rejected() -> None:
    with pytest.raises(DataValidationError, match="no transactions"):
        prepare_transactions(make_raw().iloc[:0])


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"user_id": [1, 2, 3]}, "user_id must contain only text"),
        ({"merchant_name": ["Shop", 7, "Cafe"]}, "merchant_name must contain only text"),
        ({"merchant_name": ["Shop", "  ", "Cafe"]}, "merchant_name is blank"),
        ({"transaction_date": [45000, 45001, 45002]}, "must be datetimes"),
        ({"transaction_date": ["2025-11-03"] * 3}, "must be datetimes"),
        ({"transaction_date": pd.Timestamp("2025-11-03", tz="UTC")}, "without a timezone"),
        ({"transaction_amount": [40.5, -2500.0, 12.0]}, "whole numbers"),
        ({"transaction_amount": ["40", "-2500", "12"]}, "whole numbers"),
        ({"user_id": ["../etc", "usr_1", "usr_2"]}, "unsafe characters"),
        ({"user_id": ["a/b", "usr_1", "usr_2"]}, "unsafe characters"),
        ({"user_name": ["Ada Test", "Someone Else", "Bo Test"]}, "more than one user_name"),
        ({"transaction_category_detail": ["FOOD"] * 3}, "SUBCATEGORY_PARENT"),
        ({"transaction_category_detail": ["_FOOD"] * 3}, "SUBCATEGORY_PARENT"),
        ({"transaction_category_detail": ["COFFEE_"] * 3}, "SUBCATEGORY_PARENT"),
        ({"transaction_category_detail": ["coffee_food"] * 3}, "SUBCATEGORY_PARENT"),
    ],
)
def test_bad_values_are_rejected(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(DataValidationError, match=message):
        prepare_transactions(make_raw(**overrides))


def test_unsigned_amounts_are_rejected() -> None:
    """Negating an unsigned number wraps around to a huge one."""
    raw = make_raw(transaction_amount=pd.array([40, 25, 12], dtype="uint64"))

    with pytest.raises(DataValidationError, match="signed"):
        prepare_transactions(raw)


def test_error_messages_do_not_leak_names() -> None:
    raw = make_raw(user_name=["Ada Test", "Someone Else", "Bo Test"])

    with pytest.raises(DataValidationError) as error:
        prepare_transactions(raw)

    assert "Ada" not in str(error.value)
    assert "Someone" not in str(error.value)


# --- Reading Excel ---


@pytest.fixture
def write_workbook(tmp_path: Path) -> Callable[[pd.DataFrame], Path]:
    def write(df: pd.DataFrame) -> Path:
        path = tmp_path / "transactions.xlsx"
        df.to_excel(path, sheet_name="Transactions", index=False)
        return path

    return write


def test_merchant_called_na_is_not_treated_as_missing(
    write_workbook: Callable[[pd.DataFrame], Path],
) -> None:
    path = write_workbook(make_raw(merchant_name=["NA", "None", "null"]))

    assert load_transactions(path)["merchant_name"].tolist() == ["NA", "None", "null"]


def test_blank_cell_is_treated_as_missing(
    write_workbook: Callable[[pd.DataFrame], Path],
) -> None:
    path = write_workbook(make_raw(merchant_name=["Shop", None, "Cafe"]))

    with pytest.raises(DataValidationError, match="merchant_name is missing"):
        load_transactions(path)


# --- Date range ---


def test_date_range_of_no_rows_is_an_error() -> None:
    with pytest.raises(ValueError, match="no transactions"):
        date_range(prepare_transactions(make_raw()).iloc[:0])


# --- The real workbook ---


@pytest.fixture(scope="module")
def real() -> pd.DataFrame:
    return load_transactions(WORKBOOK)


def test_real_data_loads_completely(real: pd.DataFrame) -> None:
    assert real.groupby("user_id").size().to_dict() == {
        "usr_a1b2c3d4": 117,
        "usr_e5f6g7h8": 124,
        "usr_i9j0k1l2": 106,
    }


def test_real_spending_and_income_add_back_up_to_the_source(real: pd.DataFrame) -> None:
    source = pd.read_excel(WORKBOOK, sheet_name="Transactions")

    assert (real["spending"] - real["income"]).tolist() == source["transaction_amount"].tolist()


def test_today_comes_from_the_dataset_not_the_user(real: pd.DataFrame) -> None:
    sarah = real[real["user_id"] == "usr_e5f6g7h8"]

    assert date_range(real).end == date(2025, 12, 31)
    assert date_range(sarah) == DateRange(date(2025, 5, 1), date(2025, 12, 29))


def test_march_2025_is_before_every_users_data(real: pd.DataFrame) -> None:
    """Test query 6 asks about a month nobody has data for."""
    for _, rows in real.groupby("user_id"):
        assert calendar_month(2025, 3).intersect(date_range(rows)) is None
