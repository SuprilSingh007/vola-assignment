"""The shape of every error the pipeline returns instead of raising."""

from typing import Literal

from pydantic import BaseModel

ErrorCode = Literal["unknown_user", "cross_user", "unknown_tool", "invalid_arguments"]


class ErrorDetail(BaseModel):
    code: ErrorCode
    message: str
