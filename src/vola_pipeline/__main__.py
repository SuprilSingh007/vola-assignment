"""Ask questions from the command line.

One question:      uv run python -m vola_pipeline usr_a1b2c3d4 "Am I saving money?"
A conversation:    uv run python -m vola_pipeline usr_a1b2c3d4
"""

import argparse
import json
from pathlib import Path

from vola_pipeline.data import load_transactions
from vola_pipeline.pipeline import TransactionRAGPipeline


def main() -> None:
    parser = argparse.ArgumentParser(prog="vola_pipeline", description="Ask about a user's money.")
    parser.add_argument("user_id")
    parser.add_argument("prompt", nargs="?", help="leave out to have a conversation")
    parser.add_argument("--data", type=Path, default=Path("assessment_transaction_data.xlsx"))
    arguments = parser.parse_args()

    pipeline = TransactionRAGPipeline(df=load_transactions(arguments.data))
    if arguments.prompt is not None:
        print(json.dumps(pipeline.run(arguments.user_id, arguments.prompt), indent=2))
        return

    print("Ask about your money. An empty line stops.")
    while question := _read_line():
        result = pipeline.run(arguments.user_id, question)
        notes = [
            *result["visualizations"],
            *result["guardrail_flags"],
            f"{result['latency_ms']} ms",
        ]
        print(f"\n{result['response']}\n  ({', '.join(notes)})")


def _read_line() -> str:
    try:
        return input("\n> ").strip()
    except (EOFError, KeyboardInterrupt):
        return ""


if __name__ == "__main__":
    main()
