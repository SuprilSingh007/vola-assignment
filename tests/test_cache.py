import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd
import pytest

from tests.helpers import JOSE, SARAH, make_rows
from vola_pipeline.cache import (
    CONVERSATION_SECONDS,
    MAX_ANSWER_CHARACTERS,
    MAX_OPERATIONS,
    MAX_QUESTION_CHARACTERS,
    MAX_QUESTIONS,
    PROFILE_SECONDS,
    Exchange,
    InMemoryStore,
    UserCache,
    VizState,
    data_version,
)
from vola_pipeline.profile import UserProfile

CHART = VizState(chart="category_breakdown", axes=("a", "b"), filters={"period": "last_month"})


class Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


class Builder:
    """Makes profiles and counts how often it had to."""

    def __init__(self, name: str = "Ada Test") -> None:
        self.name = name
        self.built = 0

    def __call__(self) -> UserProfile:
        self.built += 1
        return UserProfile(
            name=self.name,
            first_transaction=date(2025, 5, 1),
            last_transaction=date(2025, 12, 31),
            top_categories=[],
            average_monthly_spending=100.5,
        )


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def store(clock: Clock) -> InMemoryStore:
    return InMemoryStore(clock)


@pytest.fixture
def cache(store: InMemoryStore) -> UserCache:
    return UserCache(store)


def exchange(number: int = 1, *, answer: str = "You spent $5.") -> Exchange:
    return Exchange(prompt=f"Question {number}", operations=["tool {}"], result_summary=answer)


# The profile


def test_a_profile_is_built_once_and_then_comes_from_the_cache(cache: UserCache) -> None:
    build = Builder()
    first, first_hit = cache.profile(JOSE, "v1", build)
    second, second_hit = cache.profile(JOSE, "v1", build)

    assert (first_hit, second_hit) == (False, True)
    assert first == second
    assert build.built == 1


def test_changed_data_makes_the_profile_again(cache: UserCache) -> None:
    build = Builder()
    cache.profile(JOSE, "v1", build)

    assert cache.profile(JOSE, "v2", build)[1] is False
    assert cache.profile(JOSE, "v2", build)[1] is True


def test_a_profile_expires(cache: UserCache, clock: Clock) -> None:
    build = Builder()
    cache.profile(JOSE, "v1", build)
    clock.now = PROFILE_SECONDS - 1
    assert cache.profile(JOSE, "v1", build)[1] is True

    clock.now = PROFILE_SECONDS  # using it doesn't make it last longer
    assert cache.profile(JOSE, "v1", build)[1] is False


def test_users_never_see_each_others_values(cache: UserCache) -> None:
    cache.profile(JOSE, "v1", Builder("Jose"))
    cache.remember(JOSE, exchange(), CHART)

    assert cache.profile(SARAH, "v1", Builder("Sarah"))[0].name == "Sarah"
    assert cache.history(SARAH) == []
    assert cache.viz_state(SARAH) is None


def test_keys_follow_the_assessments_pattern(cache: UserCache, store: InMemoryStore) -> None:
    cache.profile(JOSE, "v1", Builder())
    cache.remember(JOSE, exchange(), CHART)

    for name in ("profile", "query_history", "viz_state"):
        assert store.get(f"user:{JOSE}:{name}") is not None


# History and the last chart


def test_history_is_kept_in_order(cache: UserCache) -> None:
    for number in (1, 2, 3):
        cache.remember(JOSE, exchange(number), None)

    assert [each.prompt for each in cache.history(JOSE)] == [
        "Question 1",
        "Question 2",
        "Question 3",
    ]


def test_only_the_last_questions_are_kept(cache: UserCache) -> None:
    for number in range(MAX_QUESTIONS + 5):
        cache.remember(JOSE, exchange(number), None)
    history = cache.history(JOSE)

    assert len(history) == MAX_QUESTIONS == 15
    assert (history[0].prompt, history[-1].prompt) == ("Question 5", "Question 19")


def test_long_texts_are_shortened_so_the_history_cannot_grow_without_end(cache: UserCache) -> None:
    long = Exchange(prompt="q" * 4000, operations=["tool"] * 50, result_summary="a" * 9000)
    cache.remember(JOSE, long, None)
    kept = cache.history(JOSE)[0]

    assert len(kept.prompt) == MAX_QUESTION_CHARACTERS
    assert len(kept.result_summary) == MAX_ANSWER_CHARACTERS
    assert kept.result_summary.endswith("…")
    assert len(kept.operations) == MAX_OPERATIONS


def test_the_last_chart_stays_until_there_is_a_new_one(cache: UserCache) -> None:
    newer = CHART.model_copy(update={"filters": {"period": "all"}})
    cache.remember(JOSE, exchange(1), CHART)
    cache.remember(JOSE, exchange(2), None)
    assert cache.viz_state(JOSE) == CHART

    cache.remember(JOSE, exchange(3), newer)
    assert cache.viz_state(JOSE) == newer


def test_a_conversation_ends_a_day_after_the_last_question(cache: UserCache, clock: Clock) -> None:
    cache.remember(JOSE, exchange(1), CHART)
    clock.now = CONVERSATION_SECONDS - 1
    cache.remember(JOSE, exchange(2), None)
    clock.now = 2 * CONVERSATION_SECONDS - 2
    assert len(cache.history(JOSE)) == 2
    assert cache.viz_state(JOSE) == CHART

    clock.now += 1
    assert cache.history(JOSE) == []
    assert cache.viz_state(JOSE) is None


def test_questions_asked_at_the_same_time_are_all_kept() -> None:
    class SlowStore(InMemoryStore):
        """Leaves time between reading and writing for another question to get in between."""

        def get(self, key: str) -> str | None:
            value = super().get(key)
            time.sleep(0.005)
            return value

    cache = UserCache(SlowStore())
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda number: cache.remember(JOSE, exchange(number), None), range(12)))

    assert len({each.prompt for each in cache.history(JOSE)}) == 12


def test_forgetting_removes_one_user_completely(cache: UserCache) -> None:
    for user in (JOSE, SARAH):
        cache.profile(user, "v1", Builder())
        cache.remember(user, exchange(), CHART)
    cache.forget(JOSE)

    assert cache.history(JOSE) == []
    assert cache.viz_state(JOSE) is None
    assert cache.profile(JOSE, "v1", Builder())[1] is False
    assert len(cache.history(SARAH)) == 1


@pytest.mark.parametrize("text", ["{", "[]", '{"other": 1}', "null", '[{"prompt": 1}]'])
def test_values_we_cannot_read_count_as_missing(
    cache: UserCache, store: InMemoryStore, text: str
) -> None:
    for name in ("profile", "query_history", "viz_state"):
        store.set(f"user:{JOSE}:{name}", text, seconds=60)

    assert cache.profile(JOSE, "v1", Builder())[1] is False
    assert cache.history(JOSE) == []
    assert cache.viz_state(JOSE) is None


# The data's fingerprint


def test_the_version_changes_with_any_transaction() -> None:
    def rows(amount: int = 5, merchant: str = "Chewy") -> pd.DataFrame:
        return make_rows(
            ("2025-11-02", 90, "SUPPLIES_PETS", "Petco"),
            ("2025-11-03", amount, "SUPPLIES_PETS", merchant),
        )

    assert data_version(rows()) == data_version(rows())
    versions = {data_version(rows()), data_version(rows(6)), data_version(rows(merchant="Petco"))}
    assert len({*versions, data_version(rows().iloc[:1])}) == 4
