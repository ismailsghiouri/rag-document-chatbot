"""The single point of contact with the language models.

The pipeline only depends on `LLMProvider`; each provider is a class implementing it, chosen
by configuration in `app.llm.factory`.
"""

from collections.abc import Iterator
from typing import Protocol


class LLMError(RuntimeError):
    """The provider failed: unreachable, request rejected, or unexpected response."""


class LLMConfigurationError(LLMError):
    """The provider cannot be created from the current settings (e.g. a missing API key)."""


class LLMProvider(Protocol):
    def generate(self, prompt: str, *, system: str | None = None) -> str:
        """The whole answer at once."""
        ...

    def stream(self, prompt: str, *, system: str | None = None) -> Iterator[str]:
        """The answer as successive text fragments, as the model produces them.

        Raises `LLMError` (possibly after some fragments were yielded).
        """
        ...
