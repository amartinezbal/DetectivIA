"""The provider interface every backend implements."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Sequence
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from .config import LLMConfig
from .types import LLMOutputError, LLMRefusalError, LLMResponse, Message, StopReason

T = TypeVar("T", bound=BaseModel)

Prompt = str | Sequence[Message]

_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


class LLMProvider(ABC):
    """Call ``generate`` / ``stream`` / ``generate_structured``; never a vendor SDK directly."""

    name: str

    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    @property
    def model(self) -> str:
        return self.config.model

    @abstractmethod
    async def generate(
        self,
        prompt: Prompt,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        stop: list[str] | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Single completion. ``json_schema`` constrains output to JSON where supported."""

    @abstractmethod
    def stream(
        self,
        prompt: Prompt,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        stop: list[str] | None = None,
    ) -> AsyncIterator[str]:
        """Yield text chunks as they arrive (for TTS / live subtitles).

        Raises :class:`LLMRefusalError` at the end if the model refused mid-stream; the
        caller should discard what it already received.
        """

    async def generate_structured(
        self,
        prompt: Prompt,
        output_type: type[T],
        *,
        system: str | None = None,
        max_tokens: int | None = None,
    ) -> T:
        """Generate and validate into a Pydantic model (e.g. a ``Case``)."""
        response = await self.generate(
            prompt,
            system=system,
            max_tokens=max_tokens,
            json_schema=output_type.model_json_schema(),
        )
        if response.stop_reason is StopReason.REFUSAL:
            raise LLMRefusalError(f"{self.name}/{response.model} refused the request")
        if response.stop_reason is StopReason.MAX_TOKENS:
            raise LLMOutputError("output truncated at max_tokens; raise max_tokens")
        try:
            return output_type.model_validate_json(strip_code_fence(response.text))
        except ValidationError as exc:
            raise LLMOutputError(f"output does not match {output_type.__name__}: {exc}") from exc

    async def ensure_ready(self) -> None:  # noqa: B027 - optional hook
        """Raise an :class:`LLMError` saying what to do if the model cannot be used (not
        downloaded, server not running). Backends that cannot tell do nothing."""

    async def unload(self) -> None:  # noqa: B027 - optional hook
        """Free the memory the model holds on a local server, so another model can have
        the GPU. Backends that do not hold one do nothing."""

    async def aclose(self) -> None:  # noqa: B027 - optional hook
        """Release network resources."""


def to_messages(prompt: Prompt) -> list[Message]:
    if isinstance(prompt, str):
        return [Message.user(prompt)]
    return list(prompt)


def strip_code_fence(text: str) -> str:
    """Models without native structured output often wrap JSON in ```json fences."""
    match = _FENCE.match(text)
    return match.group(1) if match else text
