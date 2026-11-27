"""Choose the LLM provider from the settings (`LLM_PROVIDER`).

Adding a provider means writing a class implementing `LLMProvider` and registering a builder
in `PROVIDERS`; nothing else in the pipeline changes.
"""

from collections.abc import Callable

from app.core.config import LLMProviderName, Settings
from app.llm.base import LLMConfigurationError, LLMProvider
from app.llm.gemini import GeminiProvider
from app.llm.ollama import OllamaProvider

ProviderBuilder = Callable[[Settings], LLMProvider]


def _build_gemini(settings: Settings) -> LLMProvider:
    api_key = settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else ""
    if not api_key:
        raise LLMConfigurationError("GEMINI_API_KEY is not set")
    return GeminiProvider(
        api_key=api_key,
        model=settings.gemini_model,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_seconds,
    )


def _build_ollama(settings: Settings) -> LLMProvider:
    return OllamaProvider(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_seconds,
    )


PROVIDERS: dict[LLMProviderName, ProviderBuilder] = {
    "gemini": _build_gemini,
    "ollama": _build_ollama,
}


def create_llm_provider(settings: Settings) -> LLMProvider:
    """Raises `LLMConfigurationError` if the chosen provider is not fully configured."""
    return PROVIDERS[settings.llm_provider](settings)
