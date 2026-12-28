"""LLM provider integrations."""

from importlib import import_module
from typing import Any

from catena.providers.base import Provider

__all__ = ["Provider", "OpenAIProvider", "AnthropicProvider", "LLMProvider"]

# The implementation modules are private (_openai, not openai): a submodule named
# like a factory below would replace that factory on this package once imported.
_PROVIDER_MODULES = {
    "OpenAIProvider": "_openai",
    "AnthropicProvider": "_anthropic",
    "LLMProvider": "_llm",
}


def __getattr__(name: str) -> Any:
    """Import provider classes on first use, so their SDKs stay optional."""
    if name in _PROVIDER_MODULES:
        module = import_module(f"catena.providers.{_PROVIDER_MODULES[name]}")
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def openai(**kwargs: Any) -> Provider:
    """Create an OpenAI provider (or one for any OpenAI-compatible server).

    Keyword arguments go to `OpenAIProvider`: `api_key` (default:
    `OPENAI_API_KEY`), `model` (default `gpt-6.2-sol`), `base_url`, and
    `client` (your own async client, such as `AsyncAzureOpenAI`).
    """
    from catena.providers._openai import OpenAIProvider

    return OpenAIProvider(**kwargs)


def anthropic(**kwargs: Any) -> Provider:
    """Create an Anthropic provider.

    Keyword arguments go to `AnthropicProvider`: `api_key` (default:
    `ANTHROPIC_API_KEY`), `model` (default `claude-opus-5-5`),
    `prompt_cache` (False, True / "5m", or "1h"), and `client` (your own
    async client).
    """
    from catena.providers._anthropic import AnthropicProvider

    return AnthropicProvider(**kwargs)


def llm(model: str | None = None, **kwargs: Any) -> Provider:
    """Create a provider for any model the `llm` library can reach.

    `model` is any id from `llm models` (default: your `llm models default`);
    `key` overrides the key from llm's key store.
    """
    from catena.providers._llm import LLMProvider

    return LLMProvider(model, **kwargs)
