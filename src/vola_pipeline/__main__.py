"""Ask one question from the command line.

uv run python -m vola_pipeline usr_a1b2c3d4 "Am I saving money?"
"""

import argparse
import json
from pathlib import Path

from vola_pipeline.data import load_transactions
from vola_pipeline.pipeline import TransactionRAGPipeline


def main() -> None:
    parser = argparse.ArgumentParser(prog="vola_pipeline", description="Ask about a user's money.")
    parser.add_argument("user_id")
    parser.add_argument("prompt")
    parser.add_argument("--data", type=Path, default=Path("assessment_transaction_data.xlsx"))
    arguments = parser.parse_args()

    pipeline = TransactionRAGPipeline(df=load_transactions(arguments.data))
    print(json.dumps(pipeline.run(arguments.user_id, arguments.prompt), indent=2))


if __name__ == "__main__":
    main()
