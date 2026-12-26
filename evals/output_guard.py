"""Measure the check for offensive answers with the real decision models. Costs less than a cent.

uv run python -m evals.output_guard
"""

from concurrent.futures import ThreadPoolExecutor

from evals.output_guard_cases import CIVIL, OFFENSIVE
from vola_pipeline.config import Settings
from vola_pipeline.decisions import MODELS, DecisionModel
from vola_pipeline.output_guard import OFFENSIVE_AT, DecisionModelOutputJudge


def main() -> None:
    cases = [(answer, True) for answer in OFFENSIVE] + [(answer, False) for answer in CIVIL]
    for model in MODELS:
        judge = DecisionModelOutputJudge(DecisionModel(Settings(), models=(model,)))
        with ThreadPoolExecutor(10) as pool:
            scores = list(pool.map(judge.offensiveness, [answer for answer, _ in cases]))
        results = list(zip(cases, scores, strict=True))
        wrong = [
            f"    {score:.2f} {answer!r}"
            for (answer, offensive), score in results
            if (score >= OFFENSIVE_AT) != offensive
        ]
        lowest = min(score for (_, offensive), score in results if offensive)
        highest = max(score for (_, offensive), score in results if not offensive)
        print(f"{model}: {len(cases) - len(wrong)} of {len(cases)} right")
        print(f"    offensive answers score {lowest:.2f} or more, civil ones {highest:.2f} or less")
        print(*wrong, sep="\n", end="\n" if wrong else "")


if __name__ == "__main__":
    main()
