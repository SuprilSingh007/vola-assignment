"""One line in a local file for every request, without the names of people or merchants.

The names come from the data itself, so nobody has to maintain a list. A name that isn't in the
data ("my friend Priya") can't be recognized.
"""

import json
import logging
import re
import threading
import unicodedata
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

MAX_PROMPT = 1000
MAX_RESPONSE = 500
MAX_USER_ID = 64

USER, MERCHANT = "[user]", "[merchant]"
# Words in merchant names that say nothing about which merchant it is. Without this list the log
# is just as private, but harder to read. Everything else in a name is removed on its own too.
COMMON_WORDS = frozenset(
    "airlines best cashback cinemas coffee deposit direct employer energy factory fitness food "  # noqa: SIM905
    "foods learning medical payout pharmacy photo planet premium refund reward state theatres "
    "whole".split()
)
LETTER = r"[^\W\d_]"

logger = logging.getLogger(__name__)


class Redactor:
    """Replaces the names in `transactions` in any text."""

    def __init__(self, transactions: pd.DataFrame) -> None:
        self._users = _any_of(_user_names(transactions["user_name"].unique()))
        self._merchants = _any_of(_merchant_names(transactions["merchant_name"].unique()))

    def __call__(self, text: str) -> str:
        text = _plain(text)
        return self._merchants.sub(MERCHANT, self._users.sub(USER, text))


def _plain(text: str) -> str:
    """Remove accents and invisible characters, which would hide a name ("José")."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(
        character
        for character in text
        if not "\u0300" <= character <= "\u036f" and unicodedata.category(character) != "Cf"
    )
    return unicodedata.normalize("NFC", text)


def _words(name: str) -> list[str]:
    return re.findall(r"[^\W_]+", _plain(name))


type Words = tuple[str, ...]


def _user_names(names: Iterable[str]) -> Iterable[Words]:
    for name in names:
        words = _words(name)
        yield tuple(words)
        yield from ((word,) for word in words if len(word) > 1)


def _merchant_names(names: Iterable[str]) -> Iterable[Words]:
    for name in names:
        words = _words(name)
        yield tuple(words)
        telling = [word for word in words if word.lower() not in COMMON_WORDS]
        if len(telling) > 1:  # "B&H" for "B&H Photo"
            yield tuple(telling)
        # "Delta" for "Delta Airlines", but not "One" for "One Medical".
        yield from (
            (word,) for word in telling if len(word) >= 4 or (len(word) == 3 and word.isupper())
        )


def _pattern(words: Words) -> str:
    """Match the words with anything but letters and digits between them: "trader joes"."""
    pattern = r"[\W_]*".join(map(re.escape, words))
    if len(words) > 1 and sum(map(len, words)) >= 8:
        return pattern  # long enough to recognize inside "josebazbaz@example.com"
    # Whole words only, or "purchase" would lose its "chase".
    return rf"(?<!{LETTER}){pattern}(?:'?s)?(?!{LETTER})"


def _any_of(names: Iterable[Words]) -> re.Pattern[str]:
    # Longest first, or "Trader" would be replaced and leave "Joe's" behind.
    ordered = sorted(set(names) - {()}, key=lambda words: (-sum(map(len, words)), words))
    return re.compile("|".join(map(_pattern, ordered)) or r"(?!)", re.IGNORECASE)


class AuditLog:
    """Appends JSON lines to `path`."""

    def __init__(self, path: Path, redact: Redactor) -> None:
        self._path = path
        self._redact = redact
        self._lock = threading.Lock()

    def write(
        self,
        *,
        user_id: object,
        prompt: object,
        response: str,
        latency_ms: int,
        flags: list[str],
        tokens: int,
    ) -> None:
        """Never raises: a full disk must not cost the user their answer."""
        try:
            entry: dict[str, Any] = {
                "time": datetime.now(UTC).isoformat(timespec="milliseconds"),
                # An unknown id is whatever the caller sent, so it could be a name.
                "user_id": self._shorten(user_id, MAX_USER_ID),
                "prompt": self._shorten(prompt, MAX_PROMPT),
                "response_summary": self._shorten(response, MAX_RESPONSE),
                "latency_ms": latency_ms,
                "guardrail_flags": flags,
                "tokens": tokens,
            }
            # JSON escapes line breaks, so a question can't add a line of its own.
            line = json.dumps(entry) + "\n"
            with self._lock:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._path.open("a", encoding="utf-8") as file:
                    file.write(line)
        except Exception as error:
            logger.error("audit log failed: %s", type(error).__name__)

    def _shorten(self, value: object, limit: int) -> str:
        text = value if isinstance(value, str) else "" if value is None else str(value)
        # Names are replaced before the cut, because half a name would no longer be recognized.
        # The first cut only keeps an enormous question from taking seconds.
        text = self._redact(text[: 10 * limit])
        return text if len(text) <= limit else f"{text[:limit]}..."
