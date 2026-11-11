import pytest
from pydantic import BaseModel

from detectivia_core.llm import (
    LLMConfig,
    LLMOutputError,
    LLMSettings,
    Message,
    create_llm,
)
from detectivia_core.llm.providers.anthropic import AnthropicProvider
from detectivia_core.llm.providers.fake import FakeProvider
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
