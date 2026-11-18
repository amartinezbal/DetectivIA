import json

import httpx
import pytest
from pydantic import BaseModel

from detectivia_core.llm import (
    LLMConfig,
    LLMConnectionError,
    LLMOutputError,
    LLMProviderError,
    LLMSettings,
    Message,
    create_llm,
)
from detectivia_core.llm.providers.anthropic import AnthropicProvider
from detectivia_core.llm.providers.fake import FakeProvider
from detectivia_core.llm.providers.ollama import OllamaProvider
from detectivia_core.llm.providers.openai_compat import OpenAICompatibleProvider


def test_provider_selected_by_config() -> None:
    assert isinstance(create_llm(LLMConfig(provider="anthropic", api_key="k")), AnthropicProvider)
    assert isinstance(
        create_llm(LLMConfig(provider="openai", model="gpt-x", api_key="k")),
        OpenAICompatibleProvider,
    )
    vllm = create_llm(LLMConfig(provider="vllm", model="detectivia-npc"))
    assert isinstance(vllm, OpenAICompatibleProvider)
    assert str(vllm._client.base_url).startswith("http://localhost:8000/v1")


def test_unknown_provider() -> None:
    cfg = LLMConfig.model_construct(provider="nope")
    with pytest.raises(ValueError, match="unknown LLM provider"):
        create_llm(cfg)


def test_profiles_override_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DETECTIVIA_LLM__PROVIDER", "anthropic")
    monkeypatch.setenv("DETECTIVIA_LLM__MODEL", "claude-opus-5-5")
    monkeypatch.setenv(
        "DETECTIVIA_LLM_PROFILES", '{"npc": {"provider": "vllm", "model": "my-npc-8b"}}'
    )
    settings = LLMSettings(_env_file=None)
    npc = settings.for_profile("npc")
    assert (npc.provider, npc.model) == ("vllm", "my-npc-8b")
    assert npc.max_tokens == settings.llm.max_tokens  # inherited
    assert settings.for_profile("case_checker") == settings.llm


def test_anthropic_request_shape() -> None:
    p = AnthropicProvider(LLMConfig(api_key="k", model="claude-opus-5-5", effort="low"))
    params = p._params([Message.user("hi")], "be Rosa", None, None, json_schema={"type": "object"})
    assert params["fallbacks"] == "default"
    assert params["output_config"]["effort"] == "low"
    assert params["output_config"]["format"]["type"] == "json_schema"
    assert "temperature" not in params

    haiku = AnthropicProvider(LLMConfig(api_key="k", model="claude-haiku-5-5"))
    assert "fallbacks" not in haiku._params("hi", None, None, None)


def test_openai_request_shape() -> None:
    official = OpenAICompatibleProvider(LLMConfig(provider="openai", model="m", api_key="k"))
    params = official._params("hi", "sys", 50, 0.2, None)
    assert params["messages"][0] == {"role": "system", "content": "sys"}
    assert params["max_completion_tokens"] == 50 and params["temperature"] == 0.2

    vllm = OpenAICompatibleProvider(LLMConfig(provider="vllm", model="m"))
    assert "max_tokens" in vllm._params("hi", None, 50, None, None)


def test_vllm_thinking_switch_and_budget() -> None:
    def params(**cfg: object) -> dict[str, object]:
        llm = OpenAICompatibleProvider(LLMConfig(provider="vllm", model="m", **cfg))  # type: ignore[arg-type]
        return llm._params("hi", None, 50, None, None)

    off = params(thinking=False)
    assert off["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert off["max_tokens"] == 50
    on = params(thinking=True, thinking_tokens=4000)
    assert "extra_body" not in on and on["max_tokens"] == 4050
    assert params()["max_tokens"] == 50  # left to the model: no extra budget


class Verdict(BaseModel):
    solvable: bool
    issues: list[str]


async def test_fake_provider_structured_output() -> None:
    llm = FakeProvider(
        LLMConfig(provider="fake"), ['```json\n{"solvable": true, "issues": []}\n```']
    )
    verdict = await llm.generate_structured("check this case", Verdict)
    assert verdict.solvable is True

    llm.queue("not json")
    with pytest.raises(LLMOutputError):
        await llm.generate_structured("again", Verdict)


async def test_fake_provider_stream_echo() -> None:
    llm = create_llm(LLMConfig(provider="fake", model="test"))
    chunks = [c async for c in llm.stream("hello there")]
    assert "".join(chunks) == "[fake:test] hello there"


# --- Ollama (native API) ------------------------------------------------------------------


def ollama(handler, **config):  # type: ignore[no-untyped-def]
    cfg = LLMConfig(provider="ollama", model="mistral-nemo", max_retries=0, **config)
    return OllamaProvider(cfg, transport=httpx.MockTransport(handler))


def chat_reply(**extra):  # type: ignore[no-untyped-def]
    body = {
        "model": "mistral-nemo",
        "message": {"role": "assistant", "content": "Good evening."},
        "done_reason": "stop",
        "prompt_eval_count": 120,
        "eval_count": 30,
        "load_duration": 4_000_000_000,
        "eval_duration": 1_500_000_000,
        "total_duration": 6_000_000_000,
    }
    return httpx.Response(200, json=body | extra)


async def test_ollama_is_its_own_provider_and_sends_its_options() -> None:
    assert isinstance(create_llm(LLMConfig(provider="ollama", model="m")), OllamaProvider)
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return chat_reply()

    llm = ollama(handler, num_ctx=8192, keep_alive="10m", thinking=True, thinking_tokens=1000)
    reply = await llm.generate(
        "hi", system="be Rosa", max_tokens=200, json_schema={"type": "object"}
    )
    sent = seen[0]
    assert sent["messages"][0] == {"role": "system", "content": "be Rosa"}
    assert sent["options"] == {"num_predict": 1200, "num_ctx": 8192}
    assert (sent["think"], sent["keep_alive"], sent["format"]) == (True, "10m", {"type": "object"})
    assert sent["stream"] is False
    assert reply.text == "Good evening." and reply.usage.output_tokens == 30
    assert reply.timings is not None and reply.timings.load_s == 4.0
    assert reply.tokens_per_second == 20.0 and not reply.prompt_truncated


async def test_ollama_names_the_pull_command_for_a_missing_model() -> None:
    llm = ollama(lambda _: httpx.Response(404, json={"error": "model 'mistral-nemo' not found"}))
    with pytest.raises(LLMProviderError, match="ollama pull mistral-nemo"):
        await llm.generate("hi")

    tags = {"models": [{"name": "qwen3:14b"}]}
    with pytest.raises(LLMProviderError, match="ollama pull mistral-nemo"):
        await ollama(lambda _: httpx.Response(200, json=tags)).ensure_ready()
    tags = {"models": [{"name": "mistral-nemo:latest"}]}
    await ollama(lambda _: httpx.Response(200, json=tags)).ensure_ready()


async def test_ollama_reports_a_prompt_that_did_not_fit(caplog: pytest.LogCaptureFixture) -> None:
    llm = ollama(lambda _: chat_reply(prompt_eval_count=3900), num_ctx=4096)
    reply = await llm.generate("word " * 4000, max_tokens=300)
    assert reply.prompt_truncated
    assert "num_ctx" in caplog.text


async def test_ollama_stops_sending_think_to_a_model_that_cannot() -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        if "think" in body:
            return httpx.Response(400, json={"error": '"mistral-nemo" does not support thinking'})
        return chat_reply()

    llm = ollama(handler, thinking=False)
    assert (await llm.generate("hi")).text == "Good evening."
    await llm.generate("again")
    assert ["think" in body for body in seen] == [True, False, False]


async def test_ollama_unreachable_is_a_connection_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(LLMConnectionError, match="cannot reach Ollama"):
        await ollama(handler).generate("hi")
