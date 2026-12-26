"""The OpenRouter client.

`complete` returns a usable `Reply` or raises `LLMUnavailableError`, never something half-valid.
A failed request is tried again after a growing wait, and then the next model takes over:

    try again   rate limits and server errors (twice), malformed replies (once)
    next model  timeouts, no credit, a rejected request, or a wait that would take too long
    stop        a bad key or no connection, because every model would fail the same way

A model that fails five times in a row is skipped for a minute (`breaker`). All of it has to fit in
the request's `Allowance` of time and tokens.

Errors and logs hold the model and the kind of failure, never messages or the server's own text.
"""

import itertools
import json
import logging
import random
import time
from collections.abc import Callable
from typing import Any

import httpx2
import openai
from pydantic import BaseModel, Field, ValidationError

from vola_pipeline.breaker import CircuitBreaker
from vola_pipeline.config import Settings
from vola_pipeline.limits import LLM, Allowance, estimate_tokens
from vola_pipeline.messages import (
    FailedAttempt,
    FailureKind,
    LLMUnavailableError,
    Message,
    Reply,
    ToolCall,
    UnavailableFlag,
)
from vola_pipeline.mock_llm import MockLLM
from vola_pipeline.openrouter import BASE_URL, data_policy, read_before

# Tries per model by kind of failure. Anything not listed goes to the next model at once.
TRIES: dict[FailureKind, int] = {
    "rate_limited": 3,
    "server_error": 3,
    "no_connection": 3,
    "malformed": 2,
}
STOP: set[FailureKind] = {"bad_key", "no_connection"}
# A rejected request says something about the request, and no credit or a bad key about our account.
COUNTS_AGAINST_MODEL: set[FailureKind] = {"rate_limited", "server_error", "timeout", "malformed"}
GATEWAY = "openrouter"  # fails for every model at once when there is no connection
FIRST_WAIT_SECONDS = 1.0
MAX_WAIT_SECONDS = 8.0  # beyond this, another model is quicker than waiting
LAST_ROUND = (
    "You can't call any more tools. Answer my question now with the results you have, and say what "
    "is missing."
)

logger = logging.getLogger(__name__)


def create_llm(settings: Settings) -> LLM:
    return MockLLM() if settings.mock_llm else OpenRouterLLM(settings)


class OpenRouterLLM:
    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx2.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """`transport`, `sleep` and `clock` are only replaced in tests."""
        self._clock = clock
        self._breaker = CircuitBreaker(clock=clock)
        self._timeout = settings.llm_timeout_seconds
        self._models = settings.openrouter_models
        self._sleep = sleep
        key = settings.openrouter_api_key
        self._client = (
            openai.OpenAI(
                api_key=key.get_secret_value(),
                base_url=BASE_URL,
                max_retries=0,  # the library's own retries would multiply ours and hide them
                http_client=httpx2.Client(transport=transport) if transport else None,
            )
            if key
            else None
        )

    def complete(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]],
        *,
        must_answer: bool = False,
        allowance: Allowance | None = None,
    ) -> Reply:
        if self._client is None:
            raise LLMUnavailableError("OPENROUTER_API_KEY is not set")

        allowance = allowance or Allowance(clock=self._clock)
        input_tokens = estimate_tokens(messages, tools)
        failed: list[FailedAttempt] = []
        for model in self._models:
            for tried in itertools.count(1):
                if not self._breaker.allows(model):
                    failed.append(FailedAttempt(model=model, kind="circuit_open"))
                    break
                if not self._breaker.allows(GATEWAY):
                    failed.append(FailedAttempt(model=GATEWAY, kind="circuit_open"))
                    raise _unavailable(failed)
                if allowance.seconds_left <= 0:
                    raise _unavailable(failed, flag="request_timeout")
                output_tokens = allowance.output_tokens(input_tokens)
                if not output_tokens:
                    raise _unavailable(failed, flag="token_budget_exceeded")

                body = _request(model, messages, tools, must_answer, output_tokens)
                try:
                    reply = self._ask(
                        self._client, body, min(self._timeout, allowance.seconds_left)
                    )
                except _RequestFailed as failure:
                    kind, wait = failure.kind, _wait_seconds(tried, failure.wait_hint)
                    # After a timeout we don't know what it cost, so we count the whole input.
                    allowance.spend(input_tokens if kind == "timeout" else failure.tokens)
                else:
                    allowance.spend(reply.input_tokens + reply.output_tokens)
                    self._breaker.succeeded(model)
                    self._breaker.succeeded(GATEWAY)
                    return reply.model_copy(update={"failed_attempts": failed})

                failed.append(FailedAttempt(model=model, kind=kind))
                logger.warning("LLM attempt failed: model=%s kind=%s", model, kind)
                if kind == "no_connection":
                    self._breaker.failed(GATEWAY)
                elif kind in COUNTS_AGAINST_MODEL:
                    self._breaker.failed(model)
                if kind in STOP and tried >= TRIES.get(kind, 1):
                    raise _unavailable(failed)
                if tried >= TRIES.get(kind, 1) or wait > MAX_WAIT_SECONDS:
                    break
                if wait >= allowance.seconds_left:
                    raise _unavailable(failed, flag="request_timeout")
                self._sleep(wait)
        raise _unavailable(failed)

    def _ask(self, client: openai.OpenAI, body: dict[str, Any], timeout: float) -> Reply:
        deadline = self._clock() + timeout
        try:
            # The raw text, because the library accepts replies that miss required parts.
            with client.chat.completions.with_streaming_response.create(
                **body, timeout=timeout
            ) as response:
                text = read_before(response.iter_bytes(), deadline, self._clock)
        except (openai.APITimeoutError, httpx2.TimeoutException):
            raise _RequestFailed("timeout") from None
        except openai.APIConnectionError:
            raise _RequestFailed("no_connection") from None
        except httpx2.HTTPError:  # the connection broke halfway through the reply
            raise _RequestFailed("server_error") from None
        except openai.APIStatusError as error:
            raise _RequestFailed(
                _kind_of(error.status_code), _wait_hint(error.response.headers)
            ) from None
        return _read(text, body["model"])


def _request(
    model: str,
    messages: list[Message],
    tools: list[dict[str, Any]],
    must_answer: bool,
    output_tokens: int,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [_to_wire(message, model) for message in messages],
        "max_tokens": output_tokens,
        "extra_body": {
            # Low effort: the engine does the arithmetic, so long reasoning only adds cost.
            "reasoning": {"effort": "low"},
            # require_parameters: skip providers that would ignore our tools.
            "provider": {"require_parameters": True, **data_policy(model)},
        },
    }
    if tools:
        # Sent even when they may not be used, because the conversation refers to them.
        body["tools"] = tools
        if must_answer:
            body["tool_choice"] = "none"
            # Without being told, some models want one more tool and then reply with nothing.
            body["messages"].append({"role": "user", "content": LAST_ROUND})
    return body


class _RequestFailed(Exception):
    def __init__(
        self, kind: FailureKind, wait_hint: float | None = None, *, tokens: int = 0
    ) -> None:
        self.kind: FailureKind = kind
        self.wait_hint = wait_hint
        self.tokens = tokens  # what it cost all the same
        super().__init__(kind)


# The parts of a response that we rely on. Anything missing or mistyped makes it malformed.


class _Function(BaseModel):
    name: str = Field(min_length=1)
    arguments: str = ""


class _Call(BaseModel):
    id: str = Field(min_length=1)
    function: _Function


class _ReplyMessage(BaseModel):
    content: str | None = None
    tool_calls: list[_Call] | None = None
    reasoning_details: list[dict[str, Any]] | None = None


class _Choice(BaseModel):
    message: _ReplyMessage
    finish_reason: str | None = None


class _Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost: float | None = None


class _Response(BaseModel):
    choices: list[_Choice] = Field(min_length=1)
    usage: _Usage = _Usage()


def _read(text: str, model: str) -> Reply:
    """Turn a response with HTTP status 200 into a reply. OpenRouter can put errors in those too."""
    try:
        body = json.loads(text)
        if error := _embedded_error(body):
            code = error.get("code")
            raise _RequestFailed(_kind_of(code) if isinstance(code, int) else "server_error")
        response = _Response.model_validate(body)
    except (ValueError, RecursionError, ValidationError):
        raise _RequestFailed("malformed") from None

    choice = response.choices[0]
    message = choice.message
    answer = (message.content or "").strip()
    if choice.finish_reason == "length" or not (answer or message.tool_calls):
        # Cut off or empty. A cut-off answer could end in the middle of a number.
        usage = response.usage
        raise _RequestFailed("malformed", tokens=usage.prompt_tokens + usage.completion_tokens)
    return Reply(
        model=model,
        text=answer or None,
        tool_calls=[
            ToolCall(id=call.id, name=call.function.name, arguments=call.function.arguments)
            for call in message.tool_calls or []
        ],
        reasoning_details=message.reasoning_details,
        input_tokens=response.usage.prompt_tokens,
        output_tokens=response.usage.completion_tokens,
        cost_usd=response.usage.cost,
    )


def _embedded_error(body: Any) -> dict[str, Any] | None:
    """The error in the body, either at the top or on the first choice."""
    if not isinstance(body, dict):
        return None
    choices = body.get("choices")
    first = choices[0] if isinstance(choices, list) and choices else None
    for holder in (body, first):
        if isinstance(holder, dict) and isinstance(holder.get("error"), dict):
            error: dict[str, Any] = holder["error"]
            return error
    return None


def _kind_of(status: int) -> FailureKind:
    match status:
        case 401:
            return "bad_key"
        case 402:
            return "no_credit"
        case 408:
            return "timeout"
        case 429:
            return "rate_limited"
        case _ if status >= 500:
            return "server_error"
        case _:  # 400 bad request, 403 blocked, 404 the model is gone
            return "rejected"


def _wait_hint(headers: httpx2.Headers) -> float | None:
    """How long the server asks us to wait, in seconds."""
    try:
        if "retry-after" in headers:
            return max(0.0, float(headers["retry-after"]))
        if "x-ratelimit-reset" in headers:  # milliseconds since 1970
            return max(0.0, float(headers["x-ratelimit-reset"]) / 1000 - time.time())
    except ValueError:  # Retry-After may also be a date. Our own wait is good enough then.
        pass
    return None


def _wait_seconds(tried: int, hint: float | None) -> float:
    """1, 2, 4... seconds, or longer if the server asks for it.

    Up to half is taken off at random, so that clients that failed together don't return together.
    """
    backoff = FIRST_WAIT_SECONDS * 2 ** (tried - 1) * random.uniform(0.5, 1)  # noqa: S311
    return max(backoff, hint or 0.0)


def _to_wire(message: Message, model: str) -> dict[str, Any]:
    if not isinstance(message, Reply):
        return message
    wire: dict[str, Any] = {"role": "assistant", "content": message.text}
    if message.tool_calls:
        wire["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            }
            for call in message.tool_calls
        ]
    if message.reasoning_details and message.model == model:
        # Another model can't use this, and may refuse a request that contains it.
        wire["reasoning_details"] = message.reasoning_details
    return wire


def _unavailable(
    failed: list[FailedAttempt], *, flag: UnavailableFlag | None = None
) -> LLMUnavailableError:
    if flag is None:
        nothing_called = all(each.kind == "circuit_open" for each in failed)
        flag = "llm_circuit_open" if nothing_called else "llm_unavailable"
    attempts = ", ".join(f"{each.model} {each.kind}" for each in failed)
    return LLMUnavailableError(f"no model replied: {attempts or flag}", failed, flag=flag)
