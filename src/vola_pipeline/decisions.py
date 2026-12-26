"""The client for decision models, which both guards use.

A decision model answers yes/no questions with a probability and writes no text.
"""

import logging
import time
from dataclasses import dataclass

import httpx2
from pydantic import BaseModel, Field, ValidationError

from vola_pipeline.breaker import CircuitBreaker
from vola_pipeline.config import Settings
from vola_pipeline.openrouter import BASE_URL, data_policy, read_before

# Exact versions, because the cut-offs were measured with these (see evals/).
MODELS = ("typesafe/jev-1.16", "openai/gpt-6-luna-decisions")
TIMEOUT_SECONDS = 5  # normally about 0.3

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class YesNoQuestion:
    ask: str
    yes: str  # when the answer is yes
    no: str


class JudgeUnavailableError(Exception):
    """No decision model gave a usable answer."""


class _Answer(BaseModel):
    noul: float = Field(ge=0, le=1)  # the probability of yes


class _Response(BaseModel):
    answers: dict[str, _Answer]


class DecisionModel:
    """Asks a decision model through OpenRouter, and a second one if the first fails.

    One try each and no waiting, because every question has to pass through here.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        models: tuple[str, ...] = MODELS,
        transport: httpx2.BaseTransport | None = None,
    ) -> None:
        """`models` is for evals and `transport` for tests."""
        key = settings.openrouter_api_key
        self._models = models if key else ()
        self._breaker = CircuitBreaker()
        self._client = httpx2.Client(
            headers={"Authorization": f"Bearer {key.get_secret_value()}"} if key else None,
            timeout=TIMEOUT_SECONDS,
            transport=transport,
        )

    def ask(self, state: object, questions: dict[str, YesNoQuestion]) -> dict[str, float]:
        """The probability of yes for each question, or `JudgeUnavailableError`."""
        body = {
            "state": state,
            "questions": {
                name: {
                    "type": "noul",
                    "instructions": question.ask,
                    "criteria": {"true": question.yes, "false": question.no},
                }
                for name, question in questions.items()
            },
        }
        for model in filter(self._breaker.allows, self._models):
            try:
                request = {"model": model, "provider": data_policy(model), **body}
                deadline = time.monotonic() + TIMEOUT_SECONDS
                with self._client.stream("POST", f"{BASE_URL}/decisions", json=request) as response:
                    response.raise_for_status()
                    text = read_before(response.iter_bytes(), deadline)
                answers = _Response.model_validate_json(text).answers
                probabilities = {name: answers[name].noul for name in questions}
                self._breaker.succeeded(model)
                return probabilities
            except (httpx2.HTTPError, ValidationError, KeyError) as error:
                if not _is_rejected(error):
                    self._breaker.failed(model)
                # Only the type: the error itself can hold what we asked about.
                logger.warning("decision failed: model=%s error=%s", model, type(error).__name__)
        raise JudgeUnavailableError


def _is_rejected(error: Exception) -> bool:
    """A refused request says something about the request, not about the model. If it counted, one
    user's strange questions could switch the guard off for everyone."""
    return (
        isinstance(error, httpx2.HTTPStatusError)
        and error.response.status_code < 500
        and error.response.status_code != 429
    )
