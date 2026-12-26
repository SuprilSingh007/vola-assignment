"""Runtime settings, read from environment variables or a local .env file."""

from pathlib import Path
from typing import Annotated, Any

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration in one typed, immutable object.

    Real environment variables win over .env. A missing API key is allowed: the pipeline
    must still answer from raw statistics when the LLM is unavailable, so it is not a
    startup error.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_ignore_empty=True,  # `OPENROUTER_API_KEY=` means "not set", not an empty key
        extra="ignore",  # .env may hold variables that belong to other tools
        frozen=True,
    )

    openrouter_api_key: SecretStr | None = None  # SecretStr keeps the key out of reprs and logs
    # Tried in order. Two inexpensive models from different companies, so that one company's outage
    # doesn't stop us, and then a free one. NoDecode: a plain comma-separated list, not JSON.
    openrouter_models: Annotated[tuple[str, ...], NoDecode, Field(min_length=1)] = (
        "openai/gpt-6-luna",
        "anthropic/claude-haiku-5.5",
        "nvidia/nemotron-3.5-super-vl:free",
    )
    llm_timeout_seconds: float = Field(default=20, gt=0)  # for one reply
    # For everything together. The last 10 seconds are kept for checking the answer.
    request_timeout_seconds: float = Field(default=45, gt=10)
    token_budget: int = Field(default=40_000, gt=0)  # input and output of one request together
    mock_llm: bool = False
    output_dir: Path = Path("output")
    audit_log: Path = Path("logs/audit.jsonl")

    @field_validator("openrouter_models", mode="before")
    @classmethod
    def _split_models(cls, value: Any) -> Any:
        if isinstance(value, str):
            return tuple(name.strip() for name in value.split(",") if name.strip())
        return value
