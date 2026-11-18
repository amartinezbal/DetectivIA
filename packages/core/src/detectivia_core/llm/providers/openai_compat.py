"""OpenAI and every OpenAI-compatible server: vLLM, OpenRouter, Groq, Together...
(Ollama has its own provider, ``ollama.py``.)

Pointing ``base_url`` at your own vLLM deployment is all it takes to swap in a
self-hosted, fine-tuned model.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from typing import Any

import openai

from ..base import LLMProvider, Prompt, to_messages
from ..config import DEFAULT_VLLM_BASE_URL, LLMConfig
from ..types import (
    LLMConnectionError,
    LLMProviderError,
    LLMRateLimitError,
    LLMRefusalError,
    LLMResponse,
    StopReason,
    Usage,
)

_STOP_REASONS = {
    "stop": StopReason.END,
    "length": StopReason.MAX_TOKENS,
    "content_filter": StopReason.REFUSAL,
}

# Reasoning models served without a reasoning parser put their thoughts inline.
_THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


class OpenAICompatibleProvider(LLMProvider):
    def __init__(self, config: LLMConfig) -> None:
        super().__init__(config)
        self.name = config.provider
        api_key = config.api_key.get_secret_value() if config.api_key else None
        base_url = config.base_url
        if config.provider == "vllm":
            base_url = base_url or DEFAULT_VLLM_BASE_URL
            api_key = api_key or "EMPTY"  # vLLM only checks it when started with --api-key
        self._client = openai.AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=config.timeout_s,
            max_retries=config.max_retries,
        )
        # api.openai.com wants max_completion_tokens; most compatible servers want max_tokens.
        self._max_tokens_key = (
            "max_completion_tokens"
            if config.provider == "openai" and not config.base_url
            else "max_tokens"
        )

    def _params(
        self,
        prompt: Prompt,
        system: str | None,
        max_tokens: int | None,
        temperature: float | None,
        stop: list[str] | None,
        json_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages += [m.model_dump() for m in to_messages(prompt)]
        limit = max_tokens or self.config.max_tokens
        if self.config.thinking and self.config.provider == "vllm":
            # vLLM counts the thoughts in max_tokens too; without this a short answer's
            # budget is spent thinking and the reply comes back empty.
            limit += self.config.thinking_tokens
        params: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            self._max_tokens_key: limit,
        }
        temp = temperature if temperature is not None else self.config.temperature
        if temp is not None:
            params["temperature"] = temp
        if self.config.top_p is not None:
            params["top_p"] = self.config.top_p
        if self.config.presence_penalty is not None:
            params["presence_penalty"] = self.config.presence_penalty
        if stop:
            params["stop"] = stop
        if self.config.thinking is False and self.config.provider == "vllm":
            params["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        if json_schema is not None:
            # Not strict: OpenAI strict mode forbids optional fields/defaults. We validate
            # with Pydantic afterwards anyway; vLLM uses this for guided decoding.
            params["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": json_schema, "strict": False},
            }
        return params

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
        params = self._params(prompt, system, max_tokens, temperature, stop, json_schema)
        try:
            completion = await self._client.chat.completions.create(**params)
        except Exception as exc:
            _raise_translated(exc)
            raise
        choice = completion.choices[0]
        stop_reason = _STOP_REASONS.get(choice.finish_reason or "", StopReason.OTHER)
        if getattr(choice.message, "refusal", None):
            stop_reason = StopReason.REFUSAL
        usage = completion.usage
        return LLMResponse(
            text=_THINK_BLOCK.sub("", choice.message.content or ""),
            provider=self.name,
            model=completion.model,
            stop_reason=stop_reason,
            usage=Usage(
                input_tokens=usage.prompt_tokens if usage else 0,
                output_tokens=usage.completion_tokens if usage else 0,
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
        params = self._params(prompt, system, max_tokens, temperature, stop)
        finish_reason: str | None = None
        try:
            chunks = await self._client.chat.completions.create(**params, stream=True)
            async for chunk in chunks:
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                finish_reason = choice.finish_reason or finish_reason
                if choice.delta.content:
                    yield choice.delta.content
        except Exception as exc:
            _raise_translated(exc)
            raise
        if finish_reason == "content_filter":
            raise LLMRefusalError("content filtered mid-stream; discard partial output")

    async def aclose(self) -> None:
        await self._client.close()


def _raise_translated(exc: Exception) -> None:
    if isinstance(exc, openai.RateLimitError):
        raise LLMRateLimitError(str(exc)) from exc
    if isinstance(exc, openai.APIStatusError):
        raise LLMProviderError(str(exc), status_code=exc.status_code) from exc
    if isinstance(exc, openai.APIConnectionError):
        raise LLMConnectionError(str(exc)) from exc
