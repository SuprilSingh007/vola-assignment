from tests.helpers import Clock
from vola_pipeline.breaker import FAILURES_TO_OPEN, PAUSE_SECONDS, CircuitBreaker


def fail(breaker: CircuitBreaker, name: str = "a", times: int = FAILURES_TO_OPEN) -> None:
    for _ in range(times):
        breaker.failed(name)


def test_it_opens_after_enough_failures_in_a_row() -> None:
    breaker = CircuitBreaker(clock=Clock())
    fail(breaker, times=FAILURES_TO_OPEN - 1)
    assert breaker.allows("a")

    fail(breaker, times=1)
    assert not breaker.allows("a")


def test_a_success_starts_the_count_again() -> None:
    breaker = CircuitBreaker(clock=Clock())
    fail(breaker, times=FAILURES_TO_OPEN - 1)
    breaker.succeeded("a")
    fail(breaker, times=FAILURES_TO_OPEN - 1)

    assert breaker.allows("a")


def test_services_are_counted_separately() -> None:
    breaker = CircuitBreaker(clock=Clock())
    fail(breaker, "a")

    assert breaker.allows("b")


def test_after_the_pause_only_one_caller_tries() -> None:
    clock = Clock()
    breaker = CircuitBreaker(clock=clock)
    fail(breaker)
    clock.now += PAUSE_SECONDS - 1
    assert not breaker.allows("a")

    clock.now += 1
    assert [breaker.allows("a") for _ in range(3)] == [True, False, False]


def test_a_successful_try_closes_it() -> None:
    clock = Clock()
    breaker = CircuitBreaker(clock=clock)
    fail(breaker)
    clock.now += PAUSE_SECONDS
    assert breaker.allows("a")
    breaker.succeeded("a")

    assert all(breaker.allows("a") for _ in range(3))


def test_a_failed_try_means_another_pause() -> None:
    clock = Clock()
    breaker = CircuitBreaker(clock=clock)
    fail(breaker)
    clock.now += PAUSE_SECONDS
    assert breaker.allows("a")
    clock.now += 30  # the try took a while
    fail(breaker, times=1)
    clock.now += PAUSE_SECONDS - 1
    assert not breaker.allows("a")

    clock.now += 1
    assert breaker.allows("a")


def test_a_try_that_never_reports_back_does_not_block_forever() -> None:
    clock = Clock()
    breaker = CircuitBreaker(clock=clock)
    fail(breaker)
    clock.now += PAUSE_SECONDS
    assert breaker.allows("a")
    clock.now += PAUSE_SECONDS

    assert breaker.allows("a")
