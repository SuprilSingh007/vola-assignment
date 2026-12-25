"""Runtime settings, read from environment variables or a local .env file."""

from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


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
    mock_llm: bool = False
    output_dir: Path = Path("output")
