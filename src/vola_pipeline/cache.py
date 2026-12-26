"""What we remember about a user between questions.

    user:{id}:profile         who they are, so it isn't worked out again for every question
    user:{id}:query_history   their last questions and our answers, so follow-ups make sense
    user:{id}:viz_state       the last chart, so "now show that for last month" works

`KeyValueStore` is the small part of Redis that we need, and values are JSON text, so moving to
Redis means writing one class. User ids can't contain ":", so two users can never share a key.
"""

import threading
import time
from collections.abc import Callable
from typing import Any, Protocol

import pandas as pd
from pydantic import BaseModel, TypeAdapter, ValidationError

from vola_pipeline.profile import UserProfile

PROFILE_SECONDS = 60 * 60
CONVERSATION_SECONDS = 24 * 60 * 60  # since the last question
MAX_QUESTIONS = 15
# Enough to understand a follow-up. The full results aren't kept: the tools can return them again.
MAX_QUESTION_CHARACTERS = 300
MAX_ANSWER_CHARACTERS = 500
MAX_OPERATIONS = 5


class Exchange(BaseModel):
    """One answered question."""

    prompt: str
    operations: list[str]  # the tools that ran, with their arguments
    result_summary: str


class VizState(BaseModel):
    """The last chart the user saw."""

    chart: str
    axes: tuple[str, str]
    filters: dict[str, Any]


class _StoredProfile(BaseModel):
    data_version: str
    profile: UserProfile


_HISTORY = TypeAdapter(list[Exchange])


class KeyValueStore(Protocol):
    def get(self, key: str) -> str | None: ...
    def set(self, key: str, value: str, *, seconds: float) -> None: ...
    def delete(self, key: str) -> None: ...


class InMemoryStore:
    """A dict whose values expire. It is lost on restart, which the assessment allows."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._values: dict[str, tuple[str, float]] = {}

    def get(self, key: str) -> str | None:
        value, expires = self._values.get(key, (None, 0.0))
        if value is not None and self._clock() >= expires:
            self._values.pop(key, None)
            return None
        return value

    def set(self, key: str, value: str, *, seconds: float) -> None:
        self._values[key] = (value, self._clock() + seconds)

    def delete(self, key: str) -> None:
        self._values.pop(key, None)


class UserCache:
    def __init__(self, store: KeyValueStore | None = None) -> None:
        self._store = store or InMemoryStore()
        # Adding to the history reads and then writes, so two questions at once could lose one.
        self._lock = threading.Lock()

    def profile(
        self, user_id: str, data_version: str, build: Callable[[], UserProfile]
    ) -> tuple[UserProfile, bool]:
        """The profile, and whether it came from the cache.

        A profile made from other data doesn't count, so changed data takes effect at once.
        """
        stored = self._read(_StoredProfile, _key(user_id, "profile"))
        if stored is not None and stored.data_version == data_version:
            return stored.profile, True
        profile = build()
        value = _StoredProfile(data_version=data_version, profile=profile)
        self._store.set(_key(user_id, "profile"), value.model_dump_json(), seconds=PROFILE_SECONDS)
        return profile, False

    def history(self, user_id: str) -> list[Exchange]:
        """Oldest first."""
        text = self._store.get(_key(user_id, "query_history"))
        try:
            return _HISTORY.validate_json(text) if text else []
        except ValidationError:  # written by another version of this program
            return []

    def viz_state(self, user_id: str) -> VizState | None:
        return self._read(VizState, _key(user_id, "viz_state"))

    def remember(self, user_id: str, exchange: Exchange, chart: VizState | None) -> None:
        """Add an answered question. Without a new chart, the last one stays."""
        short = Exchange(
            prompt=_shorten(exchange.prompt, MAX_QUESTION_CHARACTERS),
            operations=exchange.operations[:MAX_OPERATIONS],
            result_summary=_shorten(exchange.result_summary, MAX_ANSWER_CHARACTERS),
        )
        with self._lock:
            history = [*self.history(user_id), short][-MAX_QUESTIONS:]
            self._store.set(
                _key(user_id, "query_history"),
                _HISTORY.dump_json(history).decode(),
                seconds=CONVERSATION_SECONDS,
            )
            chart = chart or self.viz_state(user_id)
            if chart is not None:
                self._store.set(
                    _key(user_id, "viz_state"),
                    chart.model_dump_json(),
                    seconds=CONVERSATION_SECONDS,
                )

    def forget(self, user_id: str) -> None:
        """Remove everything about a user, for example when they start over or leave."""
        for name in ("profile", "query_history", "viz_state"):
            self._store.delete(_key(user_id, name))

    def _read[Value: BaseModel](self, kind: type[Value], key: str) -> Value | None:
        text = self._store.get(key)
        try:
            return kind.model_validate_json(text) if text else None
        except ValidationError:
            return None


def data_version(transactions: pd.DataFrame) -> str:
    """A fingerprint that changes when any transaction does."""
    return f"{int(pd.util.hash_pandas_object(transactions, index=False).sum()):x}"


def _key(user_id: str, name: str) -> str:
    return f"user:{user_id}:{name}"


def _shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"
