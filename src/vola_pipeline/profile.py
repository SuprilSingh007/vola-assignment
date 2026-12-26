"""A short summary of one user, so that the model knows them before it calls any tool."""

from datetime import date

from pydantic import BaseModel

from vola_pipeline.data import date_range
from vola_pipeline.operations import Query, ResultRow, run_query
from vola_pipeline.scope import UserScope


class UserProfile(BaseModel):
    name: str
    first_transaction: date
    last_transaction: date
    transaction_count: int
    top_categories: list[ResultRow]
    average_monthly_spending: float | None  # None for a user who never spent anything


def build_profile(scope: UserScope) -> UserProfile:
    dates = date_range(scope.rows)
    categories = Query(metric="spending", period="all", group_by="parent_category", top_n=5)
    average = Query(metric="spending", period="all", aggregate="monthly_average")
    return UserProfile(
        name=scope.user_name,
        first_transaction=dates.start,
        last_transaction=dates.end,
        transaction_count=len(scope.rows),
        top_categories=run_query(scope.rows, categories, today=scope.today).rows,
        average_monthly_spending=run_query(scope.rows, average, today=scope.today).overall,
    )
