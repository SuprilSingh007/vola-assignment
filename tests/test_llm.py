import json
import logging
import time
from collections.abc import Callable
from typing import Any

import httpx2
import pytest

from vola_pipeline.config import Settings
from vola_pipeline.llm import LAST_ROUND, MAX_WAIT_SECONDS, OpenRouterLLM, create_llm
from vola_pipeline.messages import LLMUnavailableError, Message, Reply, ToolCall
from vola_pipeline.mock_llm import MockLLM
from vola_pipeline.openrouter import BASE_URL

KEY = "sk-test-123"
FIRST, SECOND = "company/first", "company/second"
QUESTION: list[Message] = [{"role": "user", "content": "PRIVATE question"}]
TOOLS = [{"type": "function", "function": {"name": "look_up", "parameters": {}}}]

type Step = httpx2.Response | Exception


def reply(
    text: str | None = "Hello", finish_reason: str = "stop", **message: Any
) -> httpx2.Response:
    return httpx2.Response(
        200,
        json={
            "id": "gen-1",
            "model": "company/first-20261001",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": finish_reason,
                    "message": {"role": "assistant", "content": text, **message},
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.0015},
        },
    )


def error(status: int, **headers: str) -> httpx2.Response:
    names = {name.replace("_", "-"): value for name, value in headers.items()}
    body = {"error": {"code": status, "message": f"PRIVATE server text {KEY}"}}
    return httpx2.Response(status, json=body, headers=names)


def call(name: str = "look_up", arguments: Any = "{}", id: Any = "call_1") -> dict[str, Any]:
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}


class Network:
    """Answers each request with the next step and remembers what was sent and waited."""

    def __init__(self, *steps: Step) -> None:
        self.steps = list(steps)
        self.requests: list[httpx2.Request] = []
        self.waits: list[float] = []

    def llm(self, **settings: Any) -> OpenRouterLLM:
        options = {"openrouter_api_key": KEY, "openrouter_models": (FIRST, SECOND), **settings}
        return OpenRouterLLM(
            Settings(**options),
            transport=httpx2.MockTransport(self._answer),
            sleep=self.waits.append,
        )

    def _answer(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    @property
    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(request.content) for request in self.requests]

    @property
    def models(self) -> list[str]:
        return [body["model"] for body in self.bodies]


def kinds(failed: Reply | LLMUnavailableError) -> list[str]:
    return [attempt.kind for attempt in failed.failed_attempts]


# A normal reply


def test_a_text_reply() -> None:
    network = Network(reply("  Hello  "))
    answer = network.llm().complete(QUESTION, TOOLS)

    assert answer == Reply(
        model=FIRST, text="Hello", input_tokens=100, output_tokens=20, cost_usd=0.0015
    )
    assert network.waits == []


def test_a_reply_with_several_tool_calls() -> None:
    calls = [call(arguments='{"a": 1}'), call(name="draw", arguments="", id="call_2")]
    answer = Network(reply(None, "tool_calls", tool_calls=calls)).llm().complete(QUESTION, TOOLS)

    assert answer.text is None
    assert answer.tool_calls == [
        ToolCall(id="call_1", name="look_up", arguments='{"a": 1}'),
        ToolCall(id="call_2", name="draw", arguments=""),
    ]


def test_the_request_holds_what_openrouter_needs() -> None:
    network = Network(reply())
    network.llm().complete(QUESTION, TOOLS)

    request, body = network.requests[0], network.bodies[0]
    assert str(request.url) == f"{BASE_URL}/chat/completions"
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert body["messages"] == QUESTION
    assert body["tools"] == TOOLS
    assert body["provider"] == {"require_parameters": True, "zdr": True}


def test_free_models_may_use_providers_that_store_prompts() -> None:
    network = Network(reply())
    network.llm(openrouter_models=("company/model:free",)).complete(QUESTION, TOOLS)

    assert "zdr" not in network.bodies[0]["provider"]


def test_no_tools_field_is_sent_without_tools() -> None:
    network = Network(reply())
    network.llm().complete(QUESTION, [])

    assert "tools" not in network.bodies[0]


# Continuing a conversation

THOUGHTS = [{"type": "reasoning.encrypted", "data": "abc"}]


def continue_from(model: str, network: Network) -> dict[str, Any]:
    """Send tool results back after a reply from `model`. Returns that reply as it was sent."""
    earlier = Reply(
        model=model,
        tool_calls=[ToolCall(id="call_1", name="look_up", arguments="{}")],
        reasoning_details=THOUGHTS,
    )
    result: Message = {"role": "tool", "tool_call_id": "call_1", "content": "42"}
    network.llm().complete([*QUESTION, earlier, result], TOOLS)
    sent: dict[str, Any] = network.bodies[-1]["messages"][1]
    return sent


def test_a_reply_goes_back_with_its_reasoning_to_the_same_model() -> None:
    assert continue_from(FIRST, Network(reply())) == {
        "role": "assistant",
        "content": None,
        "tool_calls": [call()],
        "reasoning_details": THOUGHTS,
    }


def test_reasoning_is_not_sent_to_a_different_model() -> None:
    sent = continue_from(FIRST, Network(error(404), reply()))

    assert "reasoning_details" not in sent
    assert sent["tool_calls"] == [call()]


def test_reasoning_is_kept_from_the_response() -> None:
    answer = Network(reply(reasoning_details=THOUGHTS)).llm().complete(QUESTION, TOOLS)

    assert answer.reasoning_details == THOUGHTS


# Trying again


@pytest.mark.parametrize("status", [429, 500, 502, 503, 529])
def test_temporary_errors_are_retried_with_growing_waits(status: int) -> None:
    network = Network(error(status), error(status), reply())
    answer = network.llm().complete(QUESTION, TOOLS)

    assert network.models == [FIRST, FIRST, FIRST]
    assert len(answer.failed_attempts) == 2
    first, second = network.waits
    assert 0.5 <= first <= 1.0 <= second <= 2.0


def test_after_three_tries_the_next_model_takes_over_without_waiting() -> None:
    network = Network(error(429), error(429), error(429), reply())
    answer = network.llm().complete(QUESTION, TOOLS)

    assert network.models == [FIRST, FIRST, FIRST, SECOND]
    assert answer.model == SECOND
    assert len(network.waits) == 2


@pytest.mark.parametrize(
    "step", [error(400), error(402), error(403), error(404), error(408), httpx2.ReadTimeout("x")]
)
def test_errors_that_waiting_cannot_fix_go_to_the_next_model_at_once(step: Step) -> None:
    network = Network(step, reply())

    assert network.llm().complete(QUESTION, TOOLS).model == SECOND
    assert network.waits == []


def test_a_bad_key_stops_at_once() -> None:
    network = Network(error(401))

    with pytest.raises(LLMUnavailableError) as caught:
        network.llm().complete(QUESTION, TOOLS)

    assert kinds(caught.value) == ["bad_key"]
    assert network.models == [FIRST]


def test_without_a_connection_other_models_are_not_tried() -> None:
    network = Network(*[httpx2.ConnectError("x")] * 3)

    with pytest.raises(LLMUnavailableError) as caught:
        network.llm().complete(QUESTION, TOOLS)

    assert kinds(caught.value) == ["no_connection"] * 3


def test_a_short_wait_that_the_server_asks_for_is_respected() -> None:
    network = Network(error(429, retry_after="5"), reply())
    network.llm().complete(QUESTION, TOOLS)

    assert network.waits == [5.0]


def test_a_long_wait_means_the_next_model_instead() -> None:
    # What a used-up daily limit looks like: the reset is hours away.
    tonight = str(int((time.time() + 6 * 3600) * 1000))
    network = Network(error(429, x_ratelimit_reset=tonight), reply())

    assert network.llm().complete(QUESTION, TOOLS).model == SECOND
    assert network.waits == []


@pytest.mark.parametrize("value", ["Wed, 21 Oct 2026 07:28:00 GMT", "soon", "", "-5", "nan"])
def test_an_unusable_wait_falls_back_to_our_own(value: str) -> None:
    network = Network(error(429, retry_after=value), reply())
    network.llm().complete(QUESTION, TOOLS)

    assert len(network.waits) == 1
    assert 0.5 <= network.waits[0] <= 1.0 < MAX_WAIT_SECONDS


def test_when_every_model_fails_the_error_lists_the_attempts() -> None:
    network = Network(error(402), error(404))

    with pytest.raises(LLMUnavailableError) as caught:
        network.llm().complete(QUESTION, TOOLS)

    assert str(caught.value) == f"no model replied: {FIRST} no_credit, {SECOND} rejected"


# Replies with status 200 that aren't usable


@pytest.mark.parametrize(
    "bad",
    [
        reply(None),
        reply("   "),
        reply("You spent $1,2", "length"),
        reply(None, "tool_calls", tool_calls=[]),
        reply(None, "tool_calls", tool_calls=[call(name="")]),
        reply(None, "tool_calls", tool_calls=[call(id=None)]),
        reply(None, "tool_calls", tool_calls=[call(arguments={"a": 1})]),
        httpx2.Response(200, json={"choices": []}),
        httpx2.Response(200, json={}),
        httpx2.Response(200, json=[1]),
        httpx2.Response(200, text="<html>Bad gateway</html>"),
        httpx2.Response(200, text='{"choices": ['),
        httpx2.Response(200, text="[" * 200_000),
        httpx2.Response(200, text=""),
    ],
)
def test_a_malformed_reply_is_retried_once_and_then_the_next_model_is_used(
    bad: httpx2.Response,
) -> None:
    network = Network(bad, bad, reply())
    answer = network.llm().complete(QUESTION, TOOLS)

    assert network.models == [FIRST, FIRST, SECOND]
    assert kinds(answer) == ["malformed", "malformed"]


@pytest.mark.parametrize(
    ("code", "kind"), [(429, "rate_limited"), (502, "server_error"), ("oops", "server_error")]
)
def test_an_error_inside_a_successful_response_counts_as_that_error(code: Any, kind: str) -> None:
    problem = {"code": code, "message": "PRIVATE"}
    at_the_top = httpx2.Response(200, json={"error": problem})
    on_the_choice = httpx2.Response(
        200, json={"choices": [{"error": problem, "message": {"content": "You sp"}}]}
    )
    answer = Network(at_the_top, on_the_choice, reply()).llm().complete(QUESTION, TOOLS)

    assert kinds(answer) == [kind, kind]
    assert answer.text == "Hello"


# Privacy and setup


def test_logs_and_errors_never_hold_the_key_the_question_or_server_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    network = Network(error(500), error(400), error(401))

    with pytest.raises(LLMUnavailableError) as caught:
        network.llm().complete(QUESTION, TOOLS)

    text = caplog.text + str(caught.value)
    assert "server_error" in text
    assert "PRIVATE" not in text
    assert KEY not in text
    assert caught.value.__suppress_context__ or caught.value.__context__ is None


def test_a_missing_key_fails_when_asked_and_not_at_startup() -> None:
    llm = create_llm(Settings())

    with pytest.raises(LLMUnavailableError, match="OPENROUTER_API_KEY is not set"):
        llm.complete(QUESTION, TOOLS)


@pytest.mark.parametrize(("mock", "expected"), [(True, MockLLM), (False, OpenRouterLLM)])
def test_the_setting_chooses_the_client(mock: bool, expected: Callable[..., Any]) -> None:
    assert type(create_llm(Settings(mock_llm=mock, openrouter_api_key=KEY))) is expected


def test_a_forced_answer_keeps_the_tools_but_forbids_calling_them() -> None:
    network = Network(reply(), reply())
    llm = network.llm()
    llm.complete(QUESTION, TOOLS, must_answer=True)
    llm.complete(QUESTION, TOOLS)
    forced, normal = network.bodies

    assert (forced["tools"], forced["tool_choice"]) == (TOOLS, "none")
    assert forced["messages"] == [*QUESTION, {"role": "user", "content": LAST_ROUND}]
    assert "tool_choice" not in normal
    assert normal["messages"] == QUESTION
