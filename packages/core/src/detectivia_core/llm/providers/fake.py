"""Deterministic offline provider for tests and for running the stack without API keys."""

from __future__ import annotations

from collections import deque
from collections.abc import AsyncIterator, Iterable
from typing import Any

from ..base import LLMProvider, Prompt, to_messages
from ..config import LLMConfig
from ..types import LLMResponse, StopReason, Usage


class FakeProvider(LLMProvider):
    """Returns queued responses in order. When the queue is empty, returns ``default`` if
    set, otherwise echoes the last user turn."""

    name = "fake"

    def __init__(
        self, config: LLMConfig, responses: Iterable[str] = (), default: str | None = None
    ) -> None:
        super().__init__(config)
        self.responses: deque[str] = deque(responses)
        self.default = default
        self.calls: list[dict[str, Any]] = []

    def queue(self, *responses: str) -> None:
        self.responses.extend(responses)

    def _next(self, prompt: Prompt, **kwargs: Any) -> str:
        messages = to_messages(prompt)
        self.calls.append({"messages": messages, **kwargs})
        if self.responses:
            return self.responses.popleft()
        if self.default is not None:
            return self.default
        return f"[fake:{self.config.model}] {messages[-1].content}"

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
        text = self._next(prompt, system=system, json_schema=json_schema)
        return LLMResponse(
            text=text,
            provider=self.name,
            model=self.config.model,
            stop_reason=StopReason.END,
            usage=Usage(output_tokens=len(text.split())),
        )

    async def stream(
        self,
        prompt: Prompt,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        stop: list[str] | None = None,
    ) -> AsyncIterator[str]:
        text = self._next(prompt, system=system)
        for i, word in enumerate(text.split(" ")):
            yield word if i == 0 else " " + word
