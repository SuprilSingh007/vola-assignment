import dataclasses
import pickle
from typing import Any

import pandas as pd
import pytest

from tests.helpers import JOSE, MARCUS, SARAH, TODAY, WORKBOOK
from vola_pipeline.data import load_transactions
from vola_pipeline.scope import UnknownUserError, open_scope

NAMES = {JOSE: "Jose BazBaz", SARAH: "Sarah Collins", MARCUS: "Marcus Johnson"}


@pytest.fixture(scope="module")
def transactions() -> pd.DataFrame:
    return load_transactions(WORKBOOK)


@pytest.mark.parametrize(("user", "count"), [(JOSE, 117), (SARAH, 124), (MARCUS, 106)])
def test_a_scope_holds_all_of_one_users_rows_and_nobody_elses(
    transactions: pd.DataFrame, user: str, count: int
) -> None:
    scope = open_scope(transactions, user)

    assert (scope.user_id, scope.user_name) == (user, NAMES[user])
    assert len(scope.rows) == count
    assert set(scope.rows["user_id"]) == {user}


@pytest.mark.parametrize("user", [JOSE, SARAH, MARCUS])
def test_nothing_reachable_from_a_scope_belongs_to_another_user(
    transactions: pd.DataFrame, user: str
) -> None:
    # Pickling follows every reference, so this also finds data hidden behind a pandas view.
    everything = pickle.dumps(open_scope(transactions, user))

    assert user.encode() in everything
    for other in NAMES.keys() - {user}:
        assert other.encode() not in everything
        assert NAMES[other].encode() not in everything


def test_row_numbers_do_not_show_how_many_rows_others_have(transactions: pd.DataFrame) -> None:
    assert list(open_scope(transactions, MARCUS).rows.index) == list(range(106))


def test_today_comes_from_the_whole_dataset(transactions: pd.DataFrame) -> None:
    scope = open_scope(transactions, SARAH)  # her last transaction is on 29 December

    assert scope.rows["transaction_date"].max() == pd.Timestamp("2025-12-29")
    assert scope.today == TODAY


def test_changing_a_scope_does_not_change_the_data_or_another_request(
    transactions: pd.DataFrame,
) -> None:
    before = transactions.copy()
    scope, later = open_scope(transactions, JOSE), open_scope(transactions, JOSE)
    scope.rows.loc[:, "spending"] = 0

    pd.testing.assert_frame_equal(transactions, before)
    assert later.rows["spending"].sum() > 0


def test_a_scope_cannot_be_switched_to_another_user(transactions: pd.DataFrame) -> None:
    scope = open_scope(transactions, JOSE)

    with pytest.raises(dataclasses.FrozenInstanceError):
        scope.user_id = SARAH  # type: ignore[misc]


def test_printing_a_scope_shows_no_names_or_merchants(transactions: pd.DataFrame) -> None:
    text = repr(open_scope(transactions, JOSE))

    assert "Jose" not in text
    assert "merchant" not in text


@pytest.mark.parametrize(
    "user_id",
    [
        "usr_zzzzzzzz",
        "usr_a1b2c3d",  # one character short
        "USR_A1B2C3D4",
        " usr_a1b2c3d4",
        "usr_.*",
        "Jose BazBaz",
        "",
        None,
        0,
        True,
        [JOSE],
        "x" * 100_000,
    ],
)
def test_an_unknown_user_always_gets_the_same_error(
    transactions: pd.DataFrame, user_id: Any
) -> None:
    with pytest.raises(UnknownUserError) as caught:
        open_scope(transactions, user_id)

    assert caught.value.detail.model_dump() == {
        "code": "unknown_user",
        "message": "We couldn't find an account for this user_id.",
    }
    assert str(caught.value) == caught.value.detail.message
