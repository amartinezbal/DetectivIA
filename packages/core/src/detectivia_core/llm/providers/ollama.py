"""Ollama through its native API (``/api/chat``).

The OpenAI-compatible endpoint cannot set the context window, how long a model stays
loaded or whether it thinks, and it does not report load time or generation speed. With
two models taking turns on one GPU, all of those matter, so Ollama gets its own provider.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ..base import LLMProvider, Prompt, to_messages
from ..config import DEFAULT_OLLAMA_BASE_URL, LLMConfig
from ..types import (
    LLMConnectionError,
    LLMProviderError,
    LLMResponse,
    StopReason,
    Timings,
    Usage,
)

logger = logging.getLogger(__name__)

_STOP_REASONS = {"stop": StopReason.END, "length": StopReason.MAX_TOKENS}
_NS = 1e9
# Rough, on the safe side for English and Spanish prose and JSON.
_CHARS_PER_TOKEN = 3.0


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(self, config: LLMConfig, transport: httpx.AsyncBaseTransport | None = None):
        super().__init__(config)
        base_url = (config.base_url or DEFAULT_OLLAMA_BASE_URL).rstrip("/")
        base_url = base_url.removesuffix("/v1")  # accepted for older configuration
        self._client = httpx.AsyncClient(
            base_url=base_url, timeout=httpx.Timeout(config.timeout_s), transport=transport
        )
        # Sending ``think`` to a model with no thinking mode is an error; learnt on first use.
        self._send_think = config.thinking is not None

    # --- request -------------------------------------------------------------------------

    def _payload(
        self,
        prompt: Prompt,
        system: str | None,
        max_tokens: int | None,
        temperature: float | None,
        stop: list[str] | None,
        json_schema: dict[str, Any] | None = None,
        *,
        stream: bool = False,
    ) -> dict[str, Any]:
        cfg = self.config
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages += [m.model_dump() for m in to_messages(prompt)]
        predict = max_tokens or cfg.max_tokens
        if cfg.thinking:
            predict += cfg.thinking_tokens  # thoughts are generated tokens too
        options: dict[str, Any] = {"num_predict": predict}
        temp = temperature if temperature is not None else cfg.temperature
        if temp is not None:
            options["temperature"] = temp
        if cfg.top_p is not None:
            options["top_p"] = cfg.top_p
        if cfg.presence_penalty is not None:
            options["presence_penalty"] = cfg.presence_penalty
        if cfg.num_ctx is not None:
            options["num_ctx"] = cfg.num_ctx
        if stop:
            options["stop"] = stop
        payload: dict[str, Any] = {
            "model": cfg.model,
            "messages": messages,
            "stream": stream,
            "options": options,
        }
        if self._send_think:
            payload["think"] = bool(cfg.thinking)
        if cfg.keep_alive is not None:
            payload["keep_alive"] = cfg.keep_alive
        if json_schema is not None:
            payload["format"] = json_schema
        if cfg.num_ctx is not None:
            estimate = sum(len(m["content"]) for m in messages) / _CHARS_PER_TOKEN + predict
            if estimate > cfg.num_ctx:
                logger.warning(
                    "%s: about %d tokens of prompt and answer for a context of %d (num_ctx); "
                    "Ollama will cut the prompt",
                    cfg.model,
                    estimate,
                    cfg.num_ctx,
                )
        return payload

    async def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        for attempt in range(self.config.max_retries + 1):
            try:
                response = await self._client.post("/api/chat", json=payload)
            except httpx.HTTPError as exc:
                if attempt == self.config.max_retries:
                    raise LLMConnectionError(
                        f"cannot reach Ollama at {self._client.base_url}: {exc!r}"
                    ) from exc
                continue
            if response.status_code == 400 and "think" in payload and "think" in response.text:
                self._send_think = False
                payload = {k: v for k, v in payload.items() if k != "think"}
                response = await self._client.post("/api/chat", json=payload)
            self._raise_for_status(response)
            data: dict[str, Any] = response.json()
            return data
        raise AssertionError("unreachable")

    def _raise_for_status(self, response: httpx.Response) -> None:
        if response.is_success:
            return
        detail = response.text[:300]
        if response.status_code == 404:
            raise LLMProviderError(self._missing(), status_code=404)
        raise LLMProviderError(
            f"Ollama error {response.status_code} for {self.config.model}: {detail}",
            status_code=response.status_code,
        )

    def _missing(self) -> str:
        model = self.config.model
        return f"the model {model!r} is not in Ollama. Get it with:  ollama pull {model}"

    # --- calls ---------------------------------------------------------------------------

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
        payload = self._payload(prompt, system, max_tokens, temperature, stop, json_schema)
        data = await self._post(payload)
        prompt_tokens = int(data.get("prompt_eval_count") or 0)
        num_ctx = self.config.num_ctx
        truncated = bool(num_ctx and prompt_tokens >= num_ctx - payload["options"]["num_predict"])
        if truncated:
            logger.warning(
                "%s: the prompt (%d tokens) filled the context (num_ctx %d); part of it was "
                "probably cut",
                self.config.model,
                prompt_tokens,
                num_ctx,
            )
        return LLMResponse(
            text=(data.get("message") or {}).get("content") or "",
            provider=self.name,
            model=data.get("model") or self.config.model,
            stop_reason=_STOP_REASONS.get(data.get("done_reason") or "", StopReason.OTHER),
            usage=Usage(input_tokens=prompt_tokens, output_tokens=int(data.get("eval_count") or 0)),
            timings=Timings(
                load_s=(data.get("load_duration") or 0) / _NS,
                prompt_s=(data.get("prompt_eval_duration") or 0) / _NS,
                generate_s=(data.get("eval_duration") or 0) / _NS,
                total_s=(data.get("total_duration") or 0) / _NS,
            ),
            prompt_truncated=truncated,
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
        payload = self._payload(prompt, system, max_tokens, temperature, stop, stream=True)
        try:
            async with self._client.stream("POST", "/api/chat", json=payload) as response:
                if not response.is_success:
                    await response.aread()
                    self._raise_for_status(response)
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    text = (json.loads(line).get("message") or {}).get("content")
                    if text:
                        yield text
        except httpx.HTTPError as exc:
            raise LLMConnectionError(f"cannot reach Ollama: {exc!r}") from exc

    # --- model management ----------------------------------------------------------------

    async def ensure_ready(self) -> None:
        """Fail now, with the command to run, if the model has not been pulled."""
        try:
            response = await self._client.get("/api/tags")
        except httpx.HTTPError as exc:
            raise LLMConnectionError(
                f"cannot reach Ollama at {self._client.base_url} (start it with "
                f"./infra/ollama/serve.sh): {exc!r}"
            ) from exc
        self._raise_for_status(response)
        names = {m.get("name", "") for m in response.json().get("models", [])}
        model = self.config.model
        wanted = {model, f"{model}:latest"} if ":" not in model else {model}
        if not names & wanted:
            raise LLMProviderError(self._missing(), status_code=404)

    async def load(self) -> float:
        """Load the model into memory without generating; returns the seconds it took
        (near zero if it was already loaded)."""
        payload: dict[str, Any] = {"model": self.config.model, "messages": [], "stream": False}
        if self.config.num_ctx is not None:
            payload["options"] = {"num_ctx": self.config.num_ctx}
        if self.config.keep_alive is not None:
            payload["keep_alive"] = self.config.keep_alive
        started = time.monotonic()
        await self._post(payload)
        return time.monotonic() - started  # Ollama reports no load time for an empty chat

    async def unload(self) -> None:
        """Free the GPU for the next model."""
        await self._post(
            {"model": self.config.model, "messages": [], "stream": False, "keep_alive": 0}
        )

    async def aclose(self) -> None:
        await self._client.aclose()
