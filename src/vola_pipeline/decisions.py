"""The client for decision models, which both guards use.

A decision model answers yes/no questions with a probability and writes no text.
"""

import logging
from dataclasses import dataclass

import httpx2
from pydantic import BaseModel, Field, ValidationError

from vola_pipeline.config import Settings
from vola_pipeline.openrouter import BASE_URL, data_policy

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
        for model in self._models:
            try:
                request = {"model": model, "provider": data_policy(model), **body}
                response = self._client.post(f"{BASE_URL}/decisions", json=request)
                response.raise_for_status()
                answers = _Response.model_validate_json(response.content).answers
                return {name: answers[name].noul for name in questions}
            except (httpx2.HTTPError, ValidationError, KeyError) as error:
                # Only the type: the error itself can hold what we asked about.
                logger.warning("decision failed: model=%s error=%s", model, type(error).__name__)
        raise JudgeUnavailableError
