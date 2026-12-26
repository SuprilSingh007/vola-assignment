from pathlib import Path

import pytest
from pydantic import ValidationError

from vola_pipeline.config import Settings


def test_defaults_work_without_any_configuration() -> None:
    settings = Settings()

    assert settings.openrouter_api_key is None
    assert settings.mock_llm is False
    assert settings.output_dir == Path("output")
    assert settings.audit_log == Path("logs/audit.jsonl")


@pytest.mark.parametrize(
    ("name", "value"),
    [("REQUEST_TIMEOUT_SECONDS", "10"), ("LLM_TIMEOUT_SECONDS", "0"), ("TOKEN_BUDGET", "0")],
)
def test_limits_that_leave_no_room_are_refused(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError):
        Settings()


def test_api_key_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-123")

    key = Settings().openrouter_api_key

    assert key is not None
    assert key.get_secret_value() == "sk-test-123"


def test_api_key_never_appears_when_settings_are_printed_or_dumped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-123")
    settings = Settings()

    assert "sk-test-123" not in repr(settings)
    assert "sk-test-123" not in str(settings)
    assert "sk-test-123" not in settings.model_dump_json()


def test_empty_api_key_counts_as_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "")

    assert Settings().openrouter_api_key is None


@pytest.mark.parametrize(("raw", "expected"), [("1", True), ("true", True), ("0", False)])
def test_mock_llm_flag(monkeypatch: pytest.MonkeyPatch, raw: str, expected: bool) -> None:
    monkeypatch.setenv("MOCK_LLM", raw)

    assert Settings().mock_llm is expected


def test_invalid_mock_llm_value_fails_loudly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MOCK_LLM", "maybe")

    with pytest.raises(ValidationError):
        Settings()


def test_environment_variable_wins_over_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    Path(".env").write_text("OPENROUTER_API_KEY=from-file\nMOCK_LLM=1\nUNRELATED=x\n")
    monkeypatch.setenv("OPENROUTER_API_KEY", "from-env")

    settings = Settings()

    assert settings.openrouter_api_key is not None
    assert settings.openrouter_api_key.get_secret_value() == "from-env"
    assert settings.mock_llm is True


def test_settings_cannot_be_changed_after_creation() -> None:
    settings = Settings()

    with pytest.raises(ValidationError):
        settings.mock_llm = True  # type: ignore[misc]


def test_models_are_a_comma_separated_list(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_MODELS", " company/one, company/two:free ,")

    assert Settings().openrouter_models == ("company/one", "company/two:free")


def test_the_default_models_come_from_different_companies() -> None:
    models = Settings().openrouter_models

    assert len({model.split("/")[0] for model in models}) == len(models) >= 2


@pytest.mark.parametrize(
    ("name", "value"), [("OPENROUTER_MODELS", ","), ("LLM_TIMEOUT_SECONDS", "0")]
)
def test_unusable_llm_settings_fail_loudly(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)

    with pytest.raises(ValidationError):
        Settings()
