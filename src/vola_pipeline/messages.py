"""What goes to and comes from a language model, whichever one is behind it."""

from typing import Any, Literal

from pydantic import BaseModel

FailureKind = Literal[
    "rate_limited",
    "server_error",
    "malformed",
    "timeout",
    "no_credit",
    "rejected",
    "bad_key",
    "no_connection",
    "circuit_open",  # not called, because it kept failing
]
# Why there is no answer. The pipeline reports it as a guardrail flag.
UnavailableFlag = Literal[
    "llm_unavailable", "llm_circuit_open", "request_timeout", "token_budget_exceeded"
]


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: str  # JSON as the model wrote it. Untrusted: only `run_tool` reads it.


class FailedAttempt(BaseModel):
    model: str
    kind: FailureKind


class Reply(BaseModel):
    """A usable answer: text, tool calls or both."""

    model: str
    text: str | None = None
    tool_calls: list[ToolCall] = []
    # Has to go back to the same model unchanged, so it can pick up its own train of thought.
    reasoning_details: list[dict[str, Any]] | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    failed_attempts: list[FailedAttempt] = []


# System, user and tool messages are plain dicts in the OpenAI format. To continue a conversation,
# add the `Reply` itself, followed by one tool message for each of its tool calls.
type Message = dict[str, Any] | Reply


class LLMUnavailableError(Exception):
    """No model gave a usable reply. The message is safe to log."""

    def __init__(
        self,
        reason: str,
        failed_attempts: list[FailedAttempt] | None = None,
        *,
        flag: UnavailableFlag = "llm_unavailable",
    ) -> None:
        self.failed_attempts = failed_attempts or []
        self.flag: UnavailableFlag = flag
        super().__init__(reason)
