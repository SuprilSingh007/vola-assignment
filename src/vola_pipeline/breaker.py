"""A circuit breaker: stop calling a service that keeps failing, and check later if it's back.

Without one, every user waits for the full timeout while a model is down.
"""

import threading
import time
from collections import defaultdict
from collections.abc import Callable

FAILURES_TO_OPEN = 5  # in a row
PAUSE_SECONDS = 60


class CircuitBreaker:
    """Keeps count for several services by name. Safe to share between threads."""

    def __init__(
        self,
        *,
        failures: int = FAILURES_TO_OPEN,
        pause_seconds: float = PAUSE_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._limit = failures
        self._pause = pause_seconds
        self._clock = clock
        self._failures: dict[str, int] = defaultdict(int)
        self._retry_at: dict[str, float] = {}
        self._lock = threading.Lock()

    def allows(self, name: str) -> bool:
        """Whether to call it now. After a pause, one caller at a time may try."""
        with self._lock:
            if self._failures[name] < self._limit:
                return True
            now = self._clock()
            if now < self._retry_at[name]:
                return False
            # This caller tries. The others wait another pause, or until it succeeds. That also
            # holds if the caller never reports back.
            self._retry_at[name] = now + self._pause
            return True

    def succeeded(self, name: str) -> None:
        with self._lock:
            self._failures[name] = 0

    def failed(self, name: str) -> None:
        with self._lock:
            self._failures[name] += 1
            if self._failures[name] >= self._limit:
                self._retry_at[name] = self._clock() + self._pause
