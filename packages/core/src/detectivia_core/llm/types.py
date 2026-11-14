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


class Timings(BaseModel):
    """Where the time of a call went, when the backend reports it (Ollama does)."""

    load_s: float = Field(default=0.0, description="Loading the model; a model swap shows here.")
    prompt_s: float = 0.0
    generate_s: float = 0.0
    total_s: float = 0.0


class LLMResponse(BaseModel):
    text: str
    provider: str
    model: str = Field(description="Model that actually served the request.")
    stop_reason: StopReason
    usage: Usage = Field(default_factory=Usage)
    timings: Timings | None = None
    prompt_truncated: bool = Field(
        default=False, description="The prompt did not fit the context window."
    )

    @property
    def tokens_per_second(self) -> float | None:
        if not self.timings or self.timings.generate_s <= 0:
            return None
        return self.usage.output_tokens / self.timings.generate_s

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
