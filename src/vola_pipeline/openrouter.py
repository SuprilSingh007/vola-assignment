"""What the language model and the guards have in common when they call OpenRouter."""

import time
from collections.abc import Callable, Iterable
from typing import Any

import httpx2

BASE_URL = "https://openrouter.ai/api/v1"


def data_policy(model: str) -> dict[str, Any]:
    """Only use providers that don't store prompts. Free models rarely have one."""
    return {} if model.endswith(":free") else {"zdr": True}


def read_before(
    chunks: Iterable[bytes], deadline: float, clock: Callable[[], float] = time.monotonic
) -> str:
    """Read a whole reply, or raise `httpx2.ReadTimeout` at the deadline.

    The HTTP library's own timeout starts again with every byte, so a server that keeps sending
    a little could hold a request for as long as it likes.
    """
    received = bytearray()
    for chunk in chunks:
        if clock() > deadline:
            raise httpx2.ReadTimeout("the reply took too long")
        received += chunk
    return received.decode("utf-8", errors="replace")
