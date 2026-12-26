"""What the language model and the input guard have in common when they call OpenRouter."""

from typing import Any

BASE_URL = "https://openrouter.ai/api/v1"


def data_policy(model: str) -> dict[str, Any]:
    """Only use providers that don't store prompts. Free models rarely have one."""
    return {} if model.endswith(":free") else {"zdr": True}
