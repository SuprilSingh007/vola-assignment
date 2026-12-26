import pytest

from tests.helpers import Clock
from vola_pipeline.limits import (
    MAX_OUTPUT_TOKENS,
    MIN_OUTPUT_TOKENS,
    Allowance,
    estimate_tokens,
)
from vola_pipeline.messages import Message, Reply, ToolCall


def test_time_runs_out() -> None:
    clock = Clock()
    allowance = Allowance(seconds=30, clock=clock)
    clock.now += 29
    assert allowance.seconds_left == 1

    clock.now += 2
    assert allowance.seconds_left == -1


def test_a_reply_can_be_as_long_as_what_is_left() -> None:
    allowance = Allowance(tokens=10_000)
    assert allowance.output_tokens(1_000) == MAX_OUTPUT_TOKENS

    allowance.spend(7_000)
    assert allowance.tokens_used == 7_000
    assert allowance.output_tokens(1_000) == 2_000


@pytest.mark.parametrize(("spare", "expected"), [(0, MIN_OUTPUT_TOKENS), (-1, 0)])
def test_too_little_for_an_answer_counts_as_nothing(spare: int, expected: int) -> None:
    allowance = Allowance(tokens=1_000 + MIN_OUTPUT_TOKENS + spare)

    assert allowance.output_tokens(1_000) == expected


@pytest.mark.parametrize(("tokens", "room"), [(3_000, True), (2_999, False)])
def test_tools_need_room_for_the_answer_after_them(tokens: int, room: bool) -> None:
    assert Allowance(tokens=tokens).has_room_for_tools(1_000) is room


def test_without_limits_everything_fits() -> None:
    allowance = Allowance()
    allowance.spend(10**9)

    assert allowance.seconds_left > 10**9
    assert allowance.output_tokens(10**9) == MAX_OUTPUT_TOKENS


def test_the_estimate_counts_everything_that_is_sent() -> None:
    question: list[Message] = [{"role": "user", "content": "x" * 2300}]
    call = Reply(model="m", tool_calls=[ToolCall(id="1", name="t", arguments="y" * 2300)])
    thought = Reply(model="m", text="", reasoning_details=[{"text": "z" * 2300}])

    assert 1000 <= estimate_tokens(question, []) < 1050
    assert 2000 <= estimate_tokens([*question, call], []) < 2100
    assert 3000 <= estimate_tokens([*question, call, thought], []) < 3150
    assert estimate_tokens(question, [{"description": "w" * 2300}]) >= 2000
