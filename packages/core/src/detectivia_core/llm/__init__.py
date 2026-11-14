"""Provider-agnostic LLM access.

    from detectivia_core.llm import get_llm

    llm = get_llm("npc")
    reply = await llm.generate("Where were you at ten?", system=npc_prompt)

Which backend answers (Claude, OpenAI, your own vLLM server...) is decided by config only;
see :mod:`detectivia_core.llm.config`.
"""

from .base import LLMProvider, Prompt
from .config import (
    PROFILE_CASE_CHECKER,
    PROFILE_CASE_GENERATOR,
    PROFILE_CLASSIFIER,
    PROFILE_JUDGE,
    PROFILE_NPC,
    LLMConfig,
    LLMSettings,
    get_settings,
)
from .factory import close_all, create_llm, get_llm, register_provider
from .types import (
    LLMConnectionError,
    LLMError,
    LLMOutputError,
    LLMProviderError,
    LLMRateLimitError,
    LLMRefusalError,
    LLMResponse,
    Message,
    StopReason,
    Timings,
    Usage,
)

__all__ = [
    "PROFILE_CASE_CHECKER",
    "PROFILE_CASE_GENERATOR",
    "PROFILE_CLASSIFIER",
    "PROFILE_JUDGE",
    "PROFILE_NPC",
    "LLMConfig",
    "LLMConnectionError",
    "LLMError",
    "LLMOutputError",
    "LLMProvider",
    "LLMProviderError",
    "LLMRateLimitError",
    "LLMRefusalError",
    "LLMResponse",
    "LLMSettings",
    "Message",
    "Prompt",
    "StopReason",
    "Timings",
    "Usage",
    "close_all",
    "create_llm",
    "get_llm",
    "get_settings",
    "register_provider",
]
