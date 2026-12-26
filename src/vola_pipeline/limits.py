"""How much time and how many tokens one request may use, however many model calls it takes."""

import json
import math
import time
from collections.abc import Callable
from typing import Any, Protocol

from vola_pipeline.messages import Message, Reply

# On the low side of what we measured (2.3 for Claude Haiku, 4.1 for GPT-6 Luna), so that an
# estimate is too high rather than too low.
CHARACTERS_PER_TOKEN = 2.3
MAX_OUTPUT_TOKENS = 4000  # for one reply, including the model's reasoning
MIN_OUTPUT_TOKENS = 500  # with less than this, an answer would only be cut off


class Allowance:
    """What is left for one request. Every model call takes from it, also the failed ones."""

    def __init__(
        self,
        *,
        seconds: float = math.inf,
        tokens: float = math.inf,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clock = clock
        self._deadline = clock() + seconds
        self._tokens = tokens
        self.tokens_used = 0

    @property
    def seconds_left(self) -> float:
        return self._deadline - self._clock()

    @property
    def tokens_left(self) -> float:
        return self._tokens - self.tokens_used

    def spend(self, tokens: int) -> None:
        self.tokens_used += tokens

    def output_tokens(self, input_tokens: int) -> int:
        """How long a reply may be after an input of this size. 0 if there isn't enough left."""
        left = min(self.tokens_left - input_tokens, MAX_OUTPUT_TOKENS)
        return int(left) if left >= MIN_OUTPUT_TOKENS else 0

    def has_room_for_tools(self, input_tokens: int) -> bool:
        """Whether a round of tool calls would still leave enough for the answer after it."""
        return self.tokens_left >= 2 * (input_tokens + MIN_OUTPUT_TOKENS)


def estimate_tokens(messages: list[Message], tools: list[dict[str, Any]]) -> int:
    """A quick estimate. Counting exactly would need a different tokenizer for every model."""
    characters = len(json.dumps(tools)) + sum(
        len(message.model_dump_json(include={"text", "tool_calls", "reasoning_details"}))
        if isinstance(message, Reply)
        else len(json.dumps(message, ensure_ascii=False))
        for message in messages
    )
    return math.ceil(characters / CHARACTERS_PER_TOKEN)


class LLM(Protocol):
    def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        *,
        must_answer: bool = False,
        allowance: Allowance | None = None,
    ) -> Reply:
        """Return the next reply, or raise `LLMUnavailableError`.

        `must_answer` asks for text and no more tool calls. Time and tokens come out of
        `allowance`; without one there is no limit.
        """
        ...
