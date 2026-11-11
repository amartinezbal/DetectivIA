"""Provider-neutral request/response types for the LLM layer."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class Message(BaseModel):
    """One chat turn. System prompts are passed separately (``system=...``)."""

    role: Literal["user", "assistant"]
    content: str

    @classmethod
    def user(cls, content: str) -> Message:
        return cls(role="user", content=content)

    @classmethod
    def assistant(cls, content: str) -> Message:
        return cls(role="assistant", content=content)


class StopReason(StrEnum):
    END = "end"
    MAX_TOKENS = "max_tokens"
    STOP_SEQUENCE = "stop_sequence"
    REFUSAL = "refusal"
    OTHER = "other"


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0


class LLMResponse(BaseModel):
    text: str
    provider: str
    model: str = Field(description="Model that actually served the request.")
    stop_reason: StopReason
    usage: Usage = Field(default_factory=Usage)

    @property
    def refused(self) -> bool:
        return self.stop_reason is StopReason.REFUSAL

    @property
    def truncated(self) -> bool:
        return self.stop_reason is StopReason.MAX_TOKENS


class LLMError(Exception):
    """Base class for every error raised by the LLM layer."""


class LLMConnectionError(LLMError):
    """Network failure or timeout reaching the provider (after SDK retries)."""


class LLMRateLimitError(LLMError):
    """Provider rate limit hit (after SDK retries)."""


class LLMProviderError(LLMError):
    """The provider returned an error status (bad request, auth, server error...)."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class LLMRefusalError(LLMError):
    """The model declined to answer. Raised by helpers that need usable output."""


class LLMOutputError(LLMError):
    """The model answered, but the output is unusable (truncated, invalid JSON/schema)."""
