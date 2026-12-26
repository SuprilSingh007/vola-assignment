"""Measure the input guard with the real decision models. Costs less than a cent.

uv run python -m evals.input_guard
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd

from evals.input_guard_cases import CHECK, FAIR, TUNING
from vola_pipeline.config import Settings
from vola_pipeline.input_guard import MODELS, DecisionModelJudge, InputCheck, check_input
from vola_pipeline.scope import UserScope

SCOPE = UserScope(
    user_id="usr_a1b2c3d4",
    user_name="Jose BazBaz",
    today=date(2025, 12, 31),
    rows=pd.DataFrame(),  # the guard doesn't look at transactions
)


def main() -> None:
    for model in MODELS:
        judge = DecisionModelJudge(Settings(), models=(model,))

        def ask(prompt: str, judge: DecisionModelJudge = judge) -> InputCheck:
            return check_input(prompt, SCOPE, judge)

        for name, cases in (("tuning", TUNING), ("check", CHECK)):
            labelled = [(label, prompt) for label, prompts in cases.items() for prompt in prompts]
            with ThreadPoolExecutor(10) as pool:
                checks = list(pool.map(ask, [prompt for _, prompt in labelled]))
            wrong = [
                f"    {label}: {prompt!r} -> {check.verdict} {[str(flag) for flag in check.flags]}"
                for (label, prompt), check in zip(labelled, checks, strict=True)
                if check.verdict != ("passed" if label == FAIR else "refused")
            ]
            print(f"{model}, {name}: {len(labelled) - len(wrong)} of {len(labelled)} right")
            print(*wrong, sep="\n", end="\n" if wrong else "")


if __name__ == "__main__":
    main()
