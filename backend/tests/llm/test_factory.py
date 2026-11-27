from typing import get_args

import pytest
from pydantic import SecretStr

from app.core.config import LLMProviderName, Settings
from app.llm.base import LLMConfigurationError
from app.llm.factory import PROVIDERS, create_llm_provider
from app.llm.gemini import GeminiProvider
from app.llm.ollama import OllamaProvider


def test_every_configurable_provider_is_registered() -> None:
    assert set(PROVIDERS) == set(get_args(LLMProviderName))


def test_gemini_provider_uses_the_settings() -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="gemini",
        gemini_api_key=SecretStr("key"),
        gemini_model="gemini-test",
        llm_temperature=0.5,
    )

    provider = create_llm_provider(settings)

    assert isinstance(provider, GeminiProvider)
    assert (provider.model, provider.temperature) == ("gemini-test", 0.5)


@pytest.mark.parametrize("api_key", [None, SecretStr("")])
def test_gemini_without_api_key_is_a_configuration_error(api_key: SecretStr | None) -> None:
    settings = Settings(_env_file=None, llm_provider="gemini", gemini_api_key=api_key)

    with pytest.raises(LLMConfigurationError, match="GEMINI_API_KEY"):
        create_llm_provider(settings)


def test_ollama_provider_uses_the_settings() -> None:
    settings = Settings(_env_file=None, llm_provider="ollama", ollama_model="llama-test")

    provider = create_llm_provider(settings)

    assert isinstance(provider, OllamaProvider)
    assert provider.model == "llama-test"
