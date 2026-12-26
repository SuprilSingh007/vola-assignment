"""From a question to an answer.

    1. Find the user, copy their rows (`UserScope`) and get their profile (`UserCache`).
    2. Check the question (`input_guard`).
    3. Let the model call tools and write an answer.
    4. Check the answer (`grounding`, `output_guard`). It gets one chance to correct itself.
    5. Put the text, the numbers and the charts together, and remember the question.

`run` always returns a result. When something fails, the user gets a plainer answer, never an
exception.
"""

import itertools
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from pydantic import BaseModel

from vola_pipeline.audit import AuditLog, Redactor
from vola_pipeline.cache import Exchange, UserCache, VizState, data_version
from vola_pipeline.calculator import KnownNumber, known_numbers
from vola_pipeline.charts import AXES, ChartResult
from vola_pipeline.config import Settings
from vola_pipeline.data import prepare_transactions
from vola_pipeline.decisions import MODELS, TIMEOUT_SECONDS, JudgeUnavailableError
from vola_pipeline.errors import ErrorDetail
from vola_pipeline.grounding import Problem, find_problems, numbers_in
from vola_pipeline.input_guard import (
    MAX_PROMPT_CHARACTERS,
    InputJudge,
    check_input,
    create_input_judge,
)
from vola_pipeline.limits import LLM, Allowance, estimate_tokens
from vola_pipeline.llm import create_llm
from vola_pipeline.messages import LLMUnavailableError, Message, ToolCall
from vola_pipeline.output_guard import (
    OFFENSIVE_AT,
    OutputJudge,
    check_data,
    correction,
    create_output_judge,
)
from vola_pipeline.plain_answer import describe, key_figures
from vola_pipeline.profile import UserProfile, build_profile
from vola_pipeline.prompt import build_messages
from vola_pipeline.scope import UnknownUserError, UserScope, open_scope
from vola_pipeline.tools import ToolOutcome, run_tool, tool_definitions

MAX_TOOL_ROUNDS = 5
MAX_CALLS_PER_ROUND = 12
# The model gets one chance to correct itself after a round in which every call was wrong.
MAX_FAILED_ROUNDS = 2
# Instructions, tools, history and question together may take this part of the token budget.
MAX_START_SHARE = 0.25
# Kept back from the request's time, so that a late answer can still be checked.
ANSWER_CHECK_SECONDS = len(MODELS) * TIMEOUT_SECONDS

SHORTENED = (
    f"Your question was longer than {MAX_PROMPT_CHARACTERS:,} characters, "
    "so I only read the first part."
)
NO_MODEL = "I can't write a full answer right now, but here are the figures."
BROKEN = "Something went wrong on our side. Please try again."

logger = logging.getLogger(__name__)


class PipelineResult(BaseModel):
    user_name: str | None
    response: str
    data_summary: dict[str, Any] = {}
    visualizations: list[str] = []
    cache_hit: bool = False
    latency_ms: int = 0
    guardrail_flags: list[str] = []
    error: ErrorDetail | None = None


@dataclass
class _Work:
    """What one request has gathered so far. It survives a failure of the model."""

    outcomes: list[ToolOutcome] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)

    def keep(self, outcomes: list[ToolOutcome]) -> None:
        """Add results, each only once. Models sometimes ask for the same thing twice."""
        for outcome in outcomes:
            if outcome not in self.outcomes:
                self.outcomes.append(outcome)

    def flag(self, name: str) -> None:
        if name not in self.flags:
            self.flags.append(name)


class _NoAnswerError(Exception):
    """The model replied, but not with anything we can use. `flag` says what was wrong."""

    def __init__(self, flag: str = "llm_failed") -> None:
        self.flag = flag
        super().__init__(flag)


class TransactionRAGPipeline:
    def __init__(
        self,
        df: pd.DataFrame,
        *,
        settings: Settings | None = None,
        llm: LLM | None = None,
        input_judge: InputJudge | None = None,
        output_judge: OutputJudge | None = None,
        cache: UserCache | None = None,
    ) -> None:
        """Raises `DataValidationError` if `df` isn't what we expect. `df` is not changed."""
        self._settings = settings or Settings()
        self._transactions = prepare_transactions(df)
        self._llm = llm or create_llm(self._settings)
        self._input_judge = input_judge or create_input_judge(self._settings)
        self._output_judge = output_judge or create_output_judge(self._settings)
        self._audit = AuditLog(self._settings.audit_log, Redactor(self._transactions))
        self._tools = tool_definitions()
        self._data_version = data_version(self._transactions)
        self.cache = cache or UserCache()

    def run(self, user_id: str, prompt: str) -> dict[str, Any]:
        """Answer `prompt` for the signed-in user `user_id`.

        The caller must have checked who is signed in: this trusts `user_id`.
        """
        started = time.perf_counter()
        allowance = Allowance(
            seconds=self._settings.request_timeout_seconds - ANSWER_CHECK_SECONDS,
            tokens=self._settings.token_budget,
        )
        try:
            result = self._run(user_id, prompt, allowance)
        except UnknownUserError as error:
            result = PipelineResult(
                user_name=None,
                response=error.detail.message,
                guardrail_flags=["unknown_user"],
                error=error.detail,
            )
        except Exception as error:
            # Only the type, because the message could hold the user's data.
            logger.error("request failed: %s", type(error).__name__)
            result = PipelineResult(
                user_name=None,
                response=BROKEN,
                guardrail_flags=["internal_error"],
                error=ErrorDetail(code="internal_error", message=BROKEN),
            )
        result.latency_ms = round((time.perf_counter() - started) * 1000)
        self._audit.write(
            user_id=user_id,
            prompt=prompt,
            response=result.response,
            latency_ms=result.latency_ms,
            flags=result.guardrail_flags,
            tokens=allowance.tokens_used,
        )
        # `error` only appears when there is one, so a normal result has exactly the agreed keys.
        return result.model_dump(mode="json", exclude=None if result.error else {"error"})

    def _run(self, user_id: str, prompt: str, allowance: Allowance) -> PipelineResult:
        scope = open_scope(self._transactions, user_id)
        profile, cache_hit = self.cache.profile(
            user_id, self._data_version, lambda: build_profile(scope)
        )
        history = self.cache.history(user_id)
        previous = history[-1].prompt if history else None
        check = check_input(prompt, scope, self._input_judge, previous=previous)
        work = _Work(flags=[str(flag) for flag in check.flags])
        if check.refusal is not None:
            return PipelineResult(
                user_name=scope.user_name,
                response=check.refusal,
                cache_hit=cache_hit,
                guardrail_flags=work.flags,
            )

        if check.verdict == "passed":
            try:
                answer = self._ask_model(scope, profile, history, check.prompt, work, allowance)
                # Only real answers. Refused questions must not become examples for later ones.
                self.cache.remember(
                    user_id, _exchange(check.prompt, work, answer), _last_chart(work.outcomes)
                )
            except LLMUnavailableError as error:
                work.flag(error.flag)
                answer = _answer_without_model(scope, work)
            except _NoAnswerError as error:
                work.flag(error.flag)
                answer = _answer_without_model(scope, work)
        else:
            answer = _answer_without_model(scope, work)

        data = check_data(answer, work.outcomes)
        if not data.enough:
            work.flag("insufficient_data")
            answer = "\n\n".join([answer, *data.notes])
        if "prompt_shortened" in work.flags:
            answer = f"{SHORTENED}\n\n{answer}"
        return PipelineResult(
            user_name=scope.user_name,
            response=answer,
            data_summary=_summarize(scope, work.outcomes),
            visualizations=_chart_paths(work.outcomes),
            cache_hit=cache_hit,
            guardrail_flags=work.flags,
        )

    def _ask_model(
        self,
        scope: UserScope,
        profile: UserProfile,
        history: list[Exchange],
        question: str,
        work: _Work,
        allowance: Allowance,
    ) -> str:
        """Get an answer that passes the checks, or raise."""
        while True:
            messages = build_messages(
                question,
                user_id=scope.user_id,
                profile=profile,
                today=scope.today,
                history=history,
                last_chart=self.cache.viz_state(scope.user_id),
            )
            # Every round sends the start of the conversation again, so it may only be a part of
            # the budget. The oldest questions go first.
            size = estimate_tokens(messages, self._tools)
            if not history or size <= self._settings.token_budget * MAX_START_SHARE:
                break
            history = history[1:]
            work.flag("history_shortened")

        def problems_in(answer: str) -> list[Problem]:
            return find_problems(
                answer, work.outcomes, profile=profile, today=scope.today, question=question
            )

        asked = numbers_in(question)
        answer = self._converse(scope, profile, asked, messages, work, allowance)
        if problems := problems_in(answer):
            messages += [
                {"role": "assistant", "content": answer},
                {"role": "user", "content": correction(problems)},
            ]
            answer = self._converse(scope, profile, asked, messages, work, allowance)
            if problems_in(answer):
                raise _NoAnswerError("ungrounded_answer_blocked")
            work.flag("ungrounded_answer_corrected")

        try:
            offensiveness = self._output_judge.offensiveness(answer)
        except JudgeUnavailableError:
            raise _NoAnswerError("output_guard_unavailable") from None
        if offensiveness >= OFFENSIVE_AT:
            raise _NoAnswerError("offensive_answer_blocked")
        return answer

    def _converse(
        self,
        scope: UserScope,
        profile: UserProfile,
        asked: list[float],
        messages: list[Message],
        work: _Work,
        allowance: Allowance,
    ) -> str:
        """Let the model call tools until it answers. Adds the tool calls to `messages`."""
        failed_rounds = 0
        for number in itertools.count(1):
            # Better an answer from the results so far than none at all.
            must_answer = number > MAX_TOOL_ROUNDS or not allowance.has_room_for_tools(
                estimate_tokens(messages, self._tools)
            )
            reply = self._llm.complete(
                messages, self._tools, must_answer=must_answer, allowance=allowance
            )
            if must_answer or not reply.tool_calls:
                break
            outcomes: list[ToolOutcome] = []
            for position, call in enumerate(reply.tool_calls, start=1):
                # In order, so that a calculation can use a result from the same round.
                results = [each.result for each in work.outcomes + outcomes if each.result]
                known = known_numbers(results, profile, asked)
                outcomes.append(self._run_call(scope, call, position, known))
            work.keep(outcomes)
            if any(outcome.error and outcome.error.code == "cross_user" for outcome in outcomes):
                work.flag("cross_user_tool_call")
            failed_rounds = failed_rounds + 1 if all(each.error for each in outcomes) else 0
            if failed_rounds == MAX_FAILED_ROUNDS:
                raise _NoAnswerError
            messages.append(reply)
            messages += [
                _tool_message(call, outcome)
                for call, outcome in zip(reply.tool_calls, outcomes, strict=True)
            ]
        if reply.text is None or reply.tool_calls:
            raise _NoAnswerError
        return reply.text

    def _run_call(
        self, scope: UserScope, call: ToolCall, number: int, known: list[KnownNumber]
    ) -> ToolOutcome:
        if number > MAX_CALLS_PER_ROUND:
            message = f"Call at most {MAX_CALLS_PER_ROUND} tools at once."
            return ToolOutcome(tool=None, error=ErrorDetail(code="too_many_calls", message=message))
        try:
            return run_tool(
                scope,
                call.name,
                call.arguments,
                output_dir=self._settings.output_dir,
                known=known,
            )
        except Exception as error:  # a full disk, for example. The rest can still be answered.
            logger.error("tool failed: %s", type(error).__name__)
            return ToolOutcome(
                tool=None,
                error=ErrorDetail(code="tool_failed", message="This tool isn't working now."),
            )


def _tool_message(call: ToolCall, outcome: ToolOutcome) -> Message:
    # Without the path, because models like to repeat it to the user.
    content = outcome.model_dump_json(exclude_none=True, exclude={"result": {"path"}})
    return {"role": "tool", "tool_call_id": call.id, "content": content}


def _answer_without_model(scope: UserScope, work: _Work) -> str:
    """Describe the results we already have, or the user's key figures if there are none."""
    text = describe(work.outcomes)
    if not text:
        work.outcomes += key_figures(scope)
        text = describe(work.outcomes)
    return f"{NO_MODEL}\n\n{text}"


def _summarize(scope: UserScope, outcomes: list[ToolOutcome]) -> dict[str, Any]:
    """The results behind the answer, as the model saw them."""
    results = [
        outcome.model_dump(mode="json", exclude_none=True, exclude={"result": {"path"}})
        for outcome in outcomes
        if outcome.result is not None
    ]
    return {"today": scope.today.isoformat(), "results": results} if results else {}


def _exchange(question: str, work: _Work, answer: str) -> Exchange:
    operations = [
        f"{outcome.tool} {json.dumps(outcome.arguments)}"
        for outcome in work.outcomes
        if outcome.result is not None
    ]
    return Exchange(prompt=question, operations=operations, result_summary=answer)


def _last_chart(outcomes: list[ToolOutcome]) -> VizState | None:
    for outcome in reversed(outcomes):
        if isinstance(outcome.result, ChartResult) and outcome.result.path:
            chart = outcome.result.chart
            return VizState(chart=chart, axes=AXES[chart], filters=outcome.arguments)
    return None


def _chart_paths(outcomes: list[ToolOutcome]) -> list[str]:
    paths = [
        outcome.result.path
        for outcome in outcomes
        if isinstance(outcome.result, ChartResult) and outcome.result.path
    ]
    return list(dict.fromkeys(paths))
