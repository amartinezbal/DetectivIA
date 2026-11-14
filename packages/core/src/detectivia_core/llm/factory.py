"""Build providers from config. This is the only place that knows which class serves which name."""

from __future__ import annotations

from collections.abc import Callable

from .base import LLMProvider
from .config import LLMConfig, get_settings

ProviderFactory = Callable[[LLMConfig], LLMProvider]


def _anthropic(config: LLMConfig) -> LLMProvider:
    from .providers.anthropic import AnthropicProvider

    return AnthropicProvider(config)


def _openai_compatible(config: LLMConfig) -> LLMProvider:
    from .providers.openai_compat import OpenAICompatibleProvider

    return OpenAICompatibleProvider(config)


def _ollama(config: LLMConfig) -> LLMProvider:
    from .providers.ollama import OllamaProvider

    return OllamaProvider(config)


def _fake(config: LLMConfig) -> LLMProvider:
    from .providers.fake import FakeProvider

    return FakeProvider(config)


_REGISTRY: dict[str, ProviderFactory] = {
    "anthropic": _anthropic,
    "openai": _openai_compatible,
    "vllm": _openai_compatible,
    "ollama": _ollama,
    "fake": _fake,
}

_instances: dict[str, LLMProvider] = {}


def register_provider(name: str, factory: ProviderFactory) -> None:
    """Plug in another backend (e.g. a local llama.cpp binding) without touching callers."""
    _REGISTRY[name] = factory


def create_llm(config: LLMConfig) -> LLMProvider:
    try:
        factory = _REGISTRY[config.provider]
    except KeyError:
        raise ValueError(
            f"unknown LLM provider {config.provider!r}; known: {sorted(_REGISTRY)}"
        ) from None
    return factory(config)


def get_llm(profile: str = "default") -> LLMProvider:
    """Shared provider for a role (``"npc"``, ``"case_generator"``...), built from settings."""
    if profile not in _instances:
        _instances[profile] = create_llm(get_settings().for_profile(profile))
    return _instances[profile]


async def close_all() -> None:
    """Call on application shutdown."""
    for provider in _instances.values():
        await provider.aclose()
    _instances.clear()
