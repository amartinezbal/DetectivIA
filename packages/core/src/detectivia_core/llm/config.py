"""LLM configuration. Which backend serves a request is purely a config decision.

Environment variables (prefix ``DETECTIVIA_``, nested with ``__``)::

    DETECTIVIA_LLM__PROVIDER=anthropic          # anthropic | openai | vllm | ollama | fake
    DETECTIVIA_LLM__MODEL=claude-opus-5-5
    DETECTIVIA_LLM__BASE_URL=                   # OpenAI-compatible endpoint (vLLM, OpenRouter...)
    DETECTIVIA_LLM__API_KEY=                    # else ANTHROPIC_API_KEY / OPENAI_API_KEY is used

Per-role overrides are partial and merged on top of the default, so the NPC dialogue can
run on your own vLLM server while case generation stays on Claude::

    DETECTIVIA_LLM_PROFILES='{"npc": {"provider": "vllm", "model": "detectivia-npc-8b"}}'
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Literal

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ProviderName = Literal["anthropic", "openai", "vllm", "ollama", "fake"]
Effort = Literal["low", "medium", "high", "xhigh", "max"]

# Well-known roles. Any string works as a profile name; these are the ones the code uses.
PROFILE_NPC = "npc"  # in-character dialogue (latency-sensitive)
PROFILE_CLASSIFIER = "classifier"  # tactic classification of player utterances
PROFILE_CASE_GENERATOR = "case_generator"  # writes case JSON
PROFILE_CASE_CHECKER = "case_checker"  # reviews case consistency/solvability
PROFILE_JUDGE = "judge"  # leak check on NPC replies, accusation grading

DEFAULT_VLLM_BASE_URL = "http://localhost:8000/v1"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"


class LLMConfig(BaseModel):
    provider: ProviderName = "anthropic"
    model: str = "claude-opus-5-5"
    api_key: SecretStr | None = Field(
        default=None, description="Falls back to the provider SDK's own env var."
    )
    base_url: str | None = Field(
        default=None,
        description="Custom endpoint. Defaults: 'vllm' localhost:8000/v1, 'ollama' localhost:11434.",
    )
    max_tokens: int = Field(default=1024, ge=1)
    # Sampling. None = the model's default. Ignored by current Claude models, which no
    # longer accept sampling parameters. Typical: NPC voice warmer, classifier/judge at 0.
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    # Penalises tokens already used in the reply; reduces stock phrases and loops.
    presence_penalty: float | None = Field(default=None, ge=-2.0, le=2.0)
    timeout_s: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=2, ge=0)
    # Anthropic only: reasoning depth / token spend. None = model default.
    effort: Effort | None = None
    # Hybrid-reasoning open models (qwen3, deepseek-r1...): False turns thinking off for
    # faster replies. None = model default. Claude is controlled with `effort` instead.
    thinking: bool | None = None
    # Ollama and vLLM. Thoughts count as generated tokens: this much is allowed on top of
    # max_tokens when thinking is on (thinking=True; not when it is left to the model).
    thinking_tokens: int = Field(default=2048, ge=0)
    # Ollama only: context window in tokens. None = the server's (OLLAMA_CONTEXT_LENGTH).
    # A prompt that does not fit is cut silently by Ollama; the provider warns.
    num_ctx: int | None = Field(default=None, ge=512)
    # Ollama only: how long the model stays loaded after a call ("30m", "0" to unload).
    keep_alive: str | None = None
    # Anthropic only: re-run a refused request on Anthropic's recommended fallback model.
    # None = enable automatically on models that support it.
    anthropic_fallbacks: bool | None = None


class LLMSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DETECTIVIA_",
        env_nested_delimiter="__",
        env_file=".env",
        extra="ignore",
    )

    llm: LLMConfig = Field(default_factory=LLMConfig)
    llm_profiles: dict[str, dict[str, Any]] = Field(default_factory=dict)

    def for_profile(self, profile: str | None = None) -> LLMConfig:
        """Default config with the profile's partial overrides applied."""
        if not profile or profile == "default" or profile not in self.llm_profiles:
            return self.llm
        merged = self.llm.model_dump() | self.llm_profiles[profile]
        return LLMConfig.model_validate(merged)


@lru_cache
def get_settings() -> LLMSettings:
    return LLMSettings()
