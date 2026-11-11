"""Claude via the official Anthropic SDK."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from typing import Any

import anthropic

from ..base import LLMProvider, Prompt, to_messages
from ..config import LLMConfig
from ..types import (
    LLMConnectionError,
    LLMProviderError,
    LLMRateLimitError,
    LLMRefusalError,
    LLMResponse,
    StopReason,
    Usage,
)

logger = logging.getLogger(__name__)

FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Models that accept server-side `fallbacks: "default"`.
_FALLBACK_MODELS = ("claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5")

_STOP_REASONS = {
    "end_turn": StopReason.END,
    "max_tokens": StopReason.MAX_TOKENS,
    "stop_sequence": StopReason.STOP_SEQUENCE,
    "refusal": StopReason.REFUSAL,
}


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, config: LLMConfig) -> None:
        super().__init__(config)
        self._client = anthropic.AsyncAnthropic(
            api_key=config.api_key.get_secret_value() if config.api_key else None,
            base_url=config.base_url,
            timeout=config.timeout_s,
            max_retries=config.max_retries,
        )
        fallbacks = config.anthropic_fallbacks
        if fallbacks is None:
            fallbacks = config.model.startswith(_FALLBACK_MODELS)
        self._fallbacks = fallbacks
        if any(v is not None for v in (config.temperature, config.top_p, config.presence_penalty)):
            logger.info("sampling settings ignored: current Claude models reject them")

    def _params(
        self,
        prompt: Prompt,
        system: str | None,
        max_tokens: int | None,
        stop: list[str] | None,
        json_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": max_tokens or self.config.max_tokens,
            "messages": [m.model_dump() for m in to_messages(prompt)],
        }
        if system:
            params["system"] = system
        if stop:
            params["stop_sequences"] = stop
        output_config: dict[str, Any] = {}
        if self.config.effort:
            output_config["effort"] = self.config.effort
        if json_schema is not None:
            output_config["format"] = {
                "type": "json_schema",
                "schema": anthropic.transform_schema(json_schema),
            }
        if output_config:
            params["output_config"] = output_config
        if self._fallbacks:
            params["betas"] = [FALLBACK_BETA]
            params["fallbacks"] = "default"
        return params

    @property
    def _messages(self) -> Any:
        # `fallbacks` lives on the beta endpoint.
        return self._client.beta.messages if self._fallbacks else self._client.messages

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
        params = self._params(prompt, system, max_tokens, stop, json_schema)
        with _translate_errors():
            message = await self._messages.create(**params)
        return LLMResponse(
            text="".join(b.text for b in message.content if b.type == "text"),
            provider=self.name,
            model=message.model,
            stop_reason=_STOP_REASONS.get(message.stop_reason or "", StopReason.OTHER),
            usage=Usage(
                input_tokens=message.usage.input_tokens,
                output_tokens=message.usage.output_tokens,
            ),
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
        params = self._params(prompt, system, max_tokens, stop)
        with _translate_errors():
            async with self._messages.stream(**params) as stream:
                async for text in stream.text_stream:
                    yield text
                final = await stream.get_final_message()
        if final.stop_reason == "refusal":
            raise LLMRefusalError(f"{final.model} refused mid-stream; discard partial output")

    async def aclose(self) -> None:
        await self._client.close()


@contextmanager
def _translate_errors() -> Iterator[None]:
    """Map SDK exceptions (already retried by the SDK) onto the provider-neutral ones."""
    try:
        yield
    except anthropic.RateLimitError as exc:
        raise LLMRateLimitError(str(exc)) from exc
    except anthropic.APIStatusError as exc:
        raise LLMProviderError(str(exc), status_code=exc.status_code) from exc
    except anthropic.APIConnectionError as exc:  # includes APITimeoutError
        raise LLMConnectionError(str(exc)) from exc
