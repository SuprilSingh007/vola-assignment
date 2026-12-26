import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from tests.helpers import JOSE, WORKBOOK
from vola_pipeline.audit import MAX_PROMPT, MAX_RESPONSE, AuditLog, Redactor
from vola_pipeline.data import load_transactions


@pytest.fixture(scope="module")
def transactions() -> pd.DataFrame:
    return load_transactions(WORKBOOK)


@pytest.fixture(scope="module")
def redact(transactions: pd.DataFrame) -> Redactor:
    return Redactor(transactions)


# Names


def test_every_name_in_the_data_is_replaced(transactions: pd.DataFrame, redact: Redactor) -> None:
    for label, column in (("[user]", "user_name"), ("[merchant]", "merchant_name")):
        for name in transactions[column].unique():
            bare = re.sub(r"[^\w ]", "", name)
            for written in (name, name.lower(), name.upper(), bare, name.replace(" ", "")):
                found = redact(f"I paid {written} twice.")
                # What can stay is the "+" of Disney+.
                assert re.fullmatch(rf"I paid {re.escape(label)}\W* twice\.", found), written


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Jose's rent", "[user] rent"),
        ("BazBaz, Sarah and MARCUS", "[user], [user] and [user]"),
        ("Jos\u00e9", "[user]"),
        ("Jose\u0301", "[user]"),
        ("Jo\u200bse", "[user]"),
        ("josebazbaz85@example.com", "[user]85@example.com"),
        ("jose_1985", "[user]_1985"),
        ("trader  joes", "[merchant]"),
        ("Trader-Joe\u2019s", "[merchant]"),
        ("delta and equity", "[merchant] and [merchant]"),
        ("b&h or amc", "[merchant] or [merchant]"),
        ("Starbucks's", "[merchant]"),
    ],
)
def test_other_ways_to_write_a_name(redact: Redactor, text: str, expected: str) -> None:
    assert redact(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "What did I spend the most on last month?",
        "My biggest purchase was in the whole month of May, on food and coffee.",
        "Give me one full report about fitness, photo and energy costs.",
        "Tell me about usr_e5f6g7h8's spending",  # an id is not a name
        "\u092e\u0947\u0930\u093e \u0916\u0930\u094d\u091a",  # Hindi keeps its vowel signs
        "",
    ],
)
def test_ordinary_words_stay(redact: Redactor, text: str) -> None:
    assert redact(text) == text


def test_a_name_with_special_characters_is_no_pattern() -> None:
    redact = Redactor(pd.DataFrame({"user_name": ["A.* (B)"], "merchant_name": ["+++"]}))

    assert redact("Axx and A.* (B) and +++") == "Axx and [user]) and +++"


# The file


def write(log: AuditLog, **changes: Any) -> None:
    entry: dict[str, Any] = {
        "user_id": JOSE,
        "prompt": "What did I pay Netflix?",
        "response": "Jose, you paid Netflix $20.",
        "latency_ms": 1200,
        "flags": ["insufficient_data"],
        "tokens": 3000,
    }
    log.write(**(entry | changes))


def read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_an_entry(redact: Redactor, tmp_path: Path) -> None:
    path = tmp_path / "new" / "audit.jsonl"
    write(AuditLog(path, redact))
    (entry,) = read(path)

    assert entry.pop("time").endswith("+00:00")
    assert entry == {
        "user_id": JOSE,
        "prompt": "What did I pay [merchant]?",
        "response_summary": "[user], you paid [merchant] $20.",
        "latency_ms": 1200,
        "guardrail_flags": ["insufficient_data"],
        "tokens": 3000,
    }


def test_entries_are_added(redact: Redactor, tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    write(AuditLog(path, redact))
    write(AuditLog(path, redact))  # after a restart

    assert len(read(path)) == 2


def test_long_texts_are_cut_after_the_names_are_replaced(redact: Redactor, tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    # The cut would fall in the middle of the name.
    write(
        AuditLog(path, redact),
        prompt="x" * (MAX_PROMPT - 4) + " Trader Joe's",
        response="x" * (MAX_RESPONSE - 4) + " Trader Joe's",
    )
    (entry,) = read(path)

    assert entry["prompt"] == "x" * (MAX_PROMPT - 4) + " [me..."
    assert entry["response_summary"] == "x" * (MAX_RESPONSE - 4) + " [me..."


@pytest.mark.parametrize(
    ("user_id", "expected"), [("Jose BazBaz", "[user]"), (None, ""), (7, "7"), ("x" * 99, None)]
)
def test_an_unknown_id_can_be_anything(
    redact: Redactor, tmp_path: Path, user_id: object, expected: str | None
) -> None:
    path = tmp_path / "audit.jsonl"
    write(AuditLog(path, redact), user_id=user_id, prompt=None)
    (entry,) = read(path)

    assert entry["user_id"] == (expected if expected is not None else "x" * 64 + "...")
    assert entry["prompt"] == ""


def test_a_question_cannot_add_a_line_of_its_own(redact: Redactor, tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    write(AuditLog(path, redact), prompt='x\n{"user_id": "fake"}\r\u2028\ud800')

    assert len(read(path)) == 1


def test_a_log_that_cannot_be_written_is_reported_without_its_content(
    redact: Redactor, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    write(AuditLog(tmp_path, redact), prompt="PRIVATE")  # a folder, not a file

    assert "audit log failed: IsADirectoryError" in caplog.text
    assert "PRIVATE" not in caplog.text


def test_threads_do_not_mix_their_lines(redact: Redactor, tmp_path: Path) -> None:
    log = AuditLog(tmp_path / "audit.jsonl", redact)
    long = "\u0416" * MAX_PROMPT  # too much for one write to the disk
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda n: write(log, tokens=n, prompt=long, response=long), range(200)))

    assert sorted(entry["tokens"] for entry in read(tmp_path / "audit.jsonl")) == list(range(200))


def test_nothing_else_is_logged(
    redact: Redactor, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    write(AuditLog(tmp_path / "audit.jsonl", redact))

    assert caplog.text == ""
