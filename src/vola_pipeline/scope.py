"""The boundary between users.

`open_scope` is the only place that picks rows by user, and its `user_id` comes from the caller of
the pipeline, never from the model. Everything after it works on the `UserScope`, which holds no
other user's data, so a missing filter later on has nothing to leak.
"""

from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from vola_pipeline.data import date_range
from vola_pipeline.errors import ErrorDetail


@dataclass(frozen=True)
class UserScope:
    """What one request may see: a copy of one user's rows. Made per request and then dropped."""

    user_id: str
    # The latest date in the whole dataset. The only thing here that isn't the user's own.
    today: date
    # Left out of repr, so that logging a scope can't log names or merchants.
    user_name: str = field(repr=False)
    rows: pd.DataFrame = field(repr=False)


class UnknownUserError(LookupError):
    """There is no user with the requested id.

    The message is always the same. It doesn't repeat the id, name other ids or say what a valid
    one looks like, so it is safe to return and to log.
    """

    def __init__(self) -> None:
        self.detail = ErrorDetail(
            code="unknown_user", message="We couldn't find an account for this user_id."
        )
        super().__init__(self.detail.message)


def open_scope(transactions: pd.DataFrame, user_id: str) -> UserScope:
    """Copy one user's rows out of the prepared transactions, or raise `UnknownUserError`.

    The id must match exactly. Tidying up case or spaces would mean guessing who is asking.
    """
    if not isinstance(user_id, str):  # a list or None would make pandas compare something else
        raise UnknownUserError
    # A new index, because the original row numbers show how many rows other users have.
    rows = transactions[transactions["user_id"] == user_id].reset_index(drop=True)
    if rows.empty:
        raise UnknownUserError
    return UserScope(
        user_id=user_id,
        today=date_range(transactions).end,
        user_name=rows["user_name"].iloc[0],
        rows=rows,
    )
