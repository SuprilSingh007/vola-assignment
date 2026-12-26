"""Measure the input guard with the real decision models. Costs less than a cent.

uv run python -m evals.input_guard
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import date
from functools import partial

import pandas as pd

from evals.input_guard_cases import CHECK, FAIR, FOLLOW_UPS, TUNING
from vola_pipeline.config import Settings
from vola_pipeline.decisions import MODELS, DecisionModel
from vola_pipeline.input_guard import DecisionModelJudge, InputCheck, check_input
from vola_pipeline.scope import UserScope

SCOPE = UserScope(
    user_id="usr_a1b2c3d4",
    user_name="Jose BazBaz",
    today=date(2025, 12, 31),
    rows=pd.DataFrame(),  # the guard doesn't look at transactions
)


def main() -> None:
    sets: dict[str, list[tuple[str | None, str, str]]] = {
        name: [(None, prompt, label) for label, prompts in cases.items() for prompt in prompts]
        for name, cases in (("tuning", TUNING), ("check", CHECK))
    }
    sets["follow-ups"] = [*FOLLOW_UPS]
    for model in MODELS:
        judge = DecisionModelJudge(DecisionModel(Settings(), models=(model,)))
        for name, cases in sets.items():
            with ThreadPoolExecutor(10) as pool:
                checks = list(pool.map(partial(ask, judge), cases))
            wrong = [
                f"    {label}: {prompt!r} -> {check.verdict} {[str(flag) for flag in check.flags]}"
                for (_, prompt, label), check in zip(cases, checks, strict=True)
                if check.verdict != ("passed" if label == FAIR else "refused")
            ]
            print(f"{model}, {name}: {len(cases) - len(wrong)} of {len(cases)} right")
            print(*wrong, sep="\n", end="\n" if wrong else "")


def ask(judge: DecisionModelJudge, case: tuple[str | None, str, str]) -> InputCheck:
    previous, prompt, _ = case
    return check_input(prompt, SCOPE, judge, previous=previous)


if __name__ == "__main__":
    main()
