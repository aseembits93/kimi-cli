from __future__ import annotations

import pytest
from inline_snapshot import snapshot
from kosong.chat_provider.echo import EchoChatProvider
from kosong.chat_provider.kimi import Kimi
from kosong.contrib.chat_provider.openai_responses import OpenAIResponses
from pydantic import SecretStr

from kimi_cli.config import LLMModel, LLMProvider
from kimi_cli.llm import augment_provider_with_env_vars, create_llm


def test_augment_provider_with_env_vars_kimi(monkeypatch):
    provider = LLMProvider(
        type="kimi",
        base_url="https://original.test/v1",
        api_key=SecretStr("orig-key"),
    )
    model = LLMModel(
        provider="kimi",
        model="kimi-base",
        max_context_size=4096,
        capabilities=None,
    )

    monkeypatch.setenv("KIMI_BASE_URL", "https://env.test/v1")
    monkeypatch.setenv("KIMI_API_KEY", "env-key")
    monkeypatch.setenv("KIMI_MODEL_NAME", "kimi-env-model")
    monkeypatch.setenv("KIMI_MODEL_MAX_CONTEXT_SIZE", "8192")
    monkeypatch.setenv("KIMI_MODEL_CAPABILITIES", "Image_In,THINKING,unknown")

    augment_provider_with_env_vars(provider, model)

    assert provider == snapshot(
        LLMProvider(
            type="kimi",
            base_url="https://env.test/v1",
            api_key=SecretStr("env-key"),
        )
    )
    assert model == snapshot(
        LLMModel(
            provider="kimi",
            model="kimi-env-model",
            max_context_size=8192,
            capabilities={"image_in", "thinking"},
        )
    )


def test_create_llm_kimi_model_parameters(monkeypatch):
    provider = LLMProvider(
        type="kimi",
        base_url="https://api.test/v1",
        api_key=SecretStr("test-key"),
    )
    model = LLMModel(
        provider="kimi",
        model="kimi-base",
        max_context_size=4096,
        capabilities=None,
    )

    monkeypatch.setenv("KIMI_MODEL_TEMPERATURE", "0.2")
    monkeypatch.setenv("KIMI_MODEL_TOP_P", "0.8")
    monkeypatch.setenv("KIMI_MODEL_MAX_TOKENS", "1234")

    llm = create_llm(provider, model)
    assert llm is not None
    assert isinstance(llm.chat_provider, Kimi)

    assert llm.chat_provider.model_parameters == snapshot(
        {
            "base_url": "https://api.test/v1/",
            "temperature": 0.2,
            "top_p": 0.8,
            "max_tokens": 1234,
        }
    )


def test_create_llm_echo_provider():
    provider = LLMProvider(type="_echo", base_url="", api_key=SecretStr(""))
    model = LLMModel(provider="_echo", model="echo", max_context_size=1234)

    llm = create_llm(provider, model)
    assert llm is not None
    assert isinstance(llm.chat_provider, EchoChatProvider)
    assert llm.max_context_size == 1234


def test_create_llm_anthropic_with_session_id():
    from kosong.contrib.chat_provider.anthropic import Anthropic

    provider = LLMProvider(
        type="anthropic",
        base_url="https://api.anthropic.com",
        api_key=SecretStr("test-key"),
    )
    model = LLMModel(
        provider="anthropic",
        model="claude-sonnet-4-20250514",
        max_context_size=200000,
    )

    llm = create_llm(provider, model, session_id="sess-abc-123")
    assert llm is not None
    assert isinstance(llm.chat_provider, Anthropic)
    assert llm.chat_provider._metadata == snapshot({"user_id": "sess-abc-123"})


def test_create_llm_anthropic_without_session_id():
    from kosong.contrib.chat_provider.anthropic import Anthropic

    provider = LLMProvider(
        type="anthropic",
        base_url="https://api.anthropic.com",
        api_key=SecretStr("test-key"),
    )
    model = LLMModel(
        provider="anthropic",
        model="claude-sonnet-4-20250514",
        max_context_size=200000,
    )

    llm = create_llm(provider, model)
    assert llm is not None
    assert isinstance(llm.chat_provider, Anthropic)
    assert llm.chat_provider._metadata is None


def test_create_llm_requires_base_url_for_kimi():
    provider = LLMProvider(type="kimi", base_url="", api_key=SecretStr("test-key"))
    model = LLMModel(provider="kimi", model="kimi-base", max_context_size=4096)

    assert create_llm(provider, model) is None


def test_create_llm_openai_legacy_custom_headers():
    from kosong.contrib.chat_provider.openai_legacy import OpenAILegacy

    provider = LLMProvider(
        type="openai_legacy",
        base_url="https://api.openai.com/v1",
        api_key=SecretStr("test-key"),
        custom_headers={"X-Custom": "value", "X-Canary": "always"},
    )
    model = LLMModel(
        provider="openai",
        model="gpt-4o",
        max_context_size=128000,
    )

    llm = create_llm(provider, model)
    assert llm is not None
    assert isinstance(llm.chat_provider, OpenAILegacy)
    assert llm.chat_provider._client_kwargs.get("default_headers") == {
        "X-Custom": "value",
        "X-Canary": "always",
    }


def test_create_llm_openai_responses_custom_headers():
    provider = LLMProvider(
        type="openai_responses",
        base_url="https://api.openai.com/v1",
        api_key=SecretStr("test-key"),
        custom_headers={"X-Custom": "value"},
    )
    model = LLMModel(
        provider="openai",
        model="gpt-4o",
        max_context_size=128000,
    )

    llm = create_llm(provider, model)
    assert llm is not None
    assert isinstance(llm.chat_provider, OpenAIResponses)
    assert llm.chat_provider._client_kwargs.get("default_headers") == {"X-Custom": "value"}


def test_create_llm_anthropic_custom_headers():
    from kosong.contrib.chat_provider.anthropic import Anthropic

    provider = LLMProvider(
        type="anthropic",
        base_url="https://api.anthropic.com",
        api_key=SecretStr("test-key"),
        custom_headers={"X-Custom": "value"},
    )
    model = LLMModel(
        provider="anthropic",
        model="claude-sonnet-4-20250514",
        max_context_size=200000,
    )

    llm = create_llm(provider, model)
    assert llm is not None
    assert isinstance(llm.chat_provider, Anthropic)
    # AsyncAnthropic stores custom headers in _custom_headers
    assert llm.chat_provider._client._custom_headers.get("X-Custom") == "value"


def test_create_llm_google_genai_custom_headers():
    from kosong.contrib.chat_provider.google_genai import GoogleGenAI

    provider = LLMProvider(
        type="google_genai",
        base_url="https://generativelanguage.googleapis.com",
        api_key=SecretStr("test-key"),
        custom_headers={"X-Custom": "value"},
    )
    model = LLMModel(
        provider="google_genai",
        model="gemini-2.5-pro",
        max_context_size=1000000,
    )

    llm = create_llm(provider, model)
    assert llm is not None
    assert isinstance(llm.chat_provider, GoogleGenAI)
    # Google GenAI client stores http_options on _api_client
    http_options = llm.chat_provider._client._api_client._http_options
    assert http_options.headers is not None
    assert http_options.headers.get("X-Custom") == "value"


def test_create_llm_vertexai_custom_headers():
    from kosong.contrib.chat_provider.google_genai import GoogleGenAI

    provider = LLMProvider(
        type="vertexai",
        base_url="https://us-central1-aiplatform.googleapis.com",
        api_key=SecretStr("test-key"),
        custom_headers={"X-Custom": "value"},
    )
    model = LLMModel(
        provider="vertexai",
        model="gemini-2.5-pro",
        max_context_size=1000000,
    )

    llm = create_llm(provider, model)
    assert llm is not None
    assert isinstance(llm.chat_provider, GoogleGenAI)
    http_options = llm.chat_provider._client._api_client._http_options
    assert http_options.headers is not None
    assert http_options.headers.get("X-Custom") == "value"


def test_create_llm_custom_headers_isolated_between_instances():
    """Mutating headers on one instance must not affect another created from the same provider."""
    from kosong.contrib.chat_provider.openai_legacy import OpenAILegacy

    provider = LLMProvider(
        type="openai_legacy",
        base_url="https://api.openai.com/v1",
        api_key=SecretStr("test-key"),
        custom_headers={"X-Custom": "original"},
    )
    model = LLMModel(
        provider="openai",
        model="gpt-4o",
        max_context_size=128000,
    )

    llm1 = create_llm(provider, model)
    llm2 = create_llm(provider, model)
    assert llm1 is not None and llm2 is not None
    assert isinstance(llm1.chat_provider, OpenAILegacy)
    assert isinstance(llm2.chat_provider, OpenAILegacy)

    # Mutate headers on the first instance
    llm1.chat_provider._client_kwargs["default_headers"]["X-Custom"] = "mutated"

    # Second instance must be unaffected
    assert llm2.chat_provider._client_kwargs["default_headers"]["X-Custom"] == "original"
    # Original provider must also be unaffected
    assert provider.custom_headers is not None
    assert provider.custom_headers["X-Custom"] == "original"


def test_create_llm_no_custom_headers_keeps_existing_behavior():
    """When custom_headers is None, providers should work exactly as before."""
    from kosong.contrib.chat_provider.openai_legacy import OpenAILegacy

    provider = LLMProvider(
        type="openai_legacy",
        base_url="https://api.openai.com/v1",
        api_key=SecretStr("test-key"),
    )
    model = LLMModel(
        provider="openai",
        model="gpt-4o",
        max_context_size=128000,
    )

    llm = create_llm(provider, model)
    assert llm is not None
    assert isinstance(llm.chat_provider, OpenAILegacy)
    # When custom_headers is None, the SDK client should have no custom headers
    assert llm.chat_provider.client._custom_headers == {}


def test_create_llm_anthropic_bedrock_resolves_to_bedrock_client():
    from kosong.contrib.chat_provider.anthropic import Anthropic, AnthropicBedrock

    provider = LLMProvider(
        type="anthropic_bedrock",
        aws_region="us-east-1",
        aws_profile="dev",
        aws_access_key=SecretStr("AKIA_FAKE"),
        aws_secret_key=SecretStr("SECRET_FAKE"),
        aws_session_token=SecretStr("TOKEN_FAKE"),
    )
    model = LLMModel(
        provider="bedrock",
        model="anthropic.claude-opus-4-7-20260101-v1:0",
        max_context_size=200000,
    )

    llm = create_llm(provider, model, session_id="sess-bedrock")
    assert llm is not None
    assert isinstance(llm.chat_provider, AnthropicBedrock)
    # Subclass of Anthropic, so all the message-conversion and streaming
    # behaviour is shared.
    assert isinstance(llm.chat_provider, Anthropic)
    assert llm.chat_provider.model_name == "anthropic.claude-opus-4-7-20260101-v1:0"
    assert llm.chat_provider._metadata == {"user_id": "sess-bedrock"}

    client = llm.chat_provider._client
    assert client.aws_region == "us-east-1"
    assert client.aws_profile == "dev"
    assert client.aws_access_key == "AKIA_FAKE"
    assert client.aws_secret_key == "SECRET_FAKE"
    assert client.aws_session_token == "TOKEN_FAKE"
    # base_url is derived from aws_region when not explicitly set.
    assert "us-east-1" in str(client.base_url)


def test_create_llm_anthropic_bedrock_without_base_url_succeeds():
    """anthropic_bedrock must not short-circuit on missing base_url — the
    SDK derives it from aws_region."""
    from kosong.contrib.chat_provider.anthropic import AnthropicBedrock

    provider = LLMProvider(type="anthropic_bedrock", aws_region="us-west-2")
    model = LLMModel(
        provider="bedrock",
        model="anthropic.claude-sonnet-4-6-v1:0",
        max_context_size=200000,
    )

    llm = create_llm(provider, model)
    assert llm is not None
    assert isinstance(llm.chat_provider, AnthropicBedrock)
    assert "us-west-2" in str(llm.chat_provider._client.base_url)


def test_create_llm_anthropic_bedrock_missing_boto3_raises_clear_error(monkeypatch):
    """Without boto3 installed, AnthropicBedrock should raise a helpful
    ModuleNotFoundError pointing at the `kosong[bedrock]` extra rather than
    failing opaquely mid-stream on the first request."""
    import sys

    monkeypatch.setitem(sys.modules, "boto3", None)

    provider = LLMProvider(type="anthropic_bedrock", aws_region="us-east-1")
    model = LLMModel(
        provider="bedrock",
        model="anthropic.claude-sonnet-4-6-v1:0",
        max_context_size=200000,
    )
    with pytest.raises(ModuleNotFoundError, match="kosong\\[bedrock\\]"):
        create_llm(provider, model)


def test_create_llm_anthropic_bedrock_thinking_routes_through_adaptive():
    """Bedrock should reuse Anthropic's thinking-effort logic — a 4.6+ Bedrock
    model ID must still be detected as adaptive-capable."""
    from kosong.contrib.chat_provider.anthropic import AnthropicBedrock

    provider = LLMProvider(type="anthropic_bedrock", aws_region="us-east-1")
    model = LLMModel(
        provider="bedrock",
        model="anthropic.claude-opus-4-7-20260101-v1:0",
        max_context_size=200000,
        capabilities={"thinking"},
    )

    llm = create_llm(provider, model, thinking=True)
    assert llm is not None
    assert isinstance(llm.chat_provider, AnthropicBedrock)
    assert llm.chat_provider.thinking_effort == "high"
    params = llm.chat_provider.model_parameters
    thinking_cfg = params.get("thinking")
    assert thinking_cfg is not None
    # Bedrock-prefixed opus-4-7 should still take the adaptive path.
    assert thinking_cfg["type"] == "adaptive"


def test_create_llm_openai_responses_thinking_false_no_reasoning_in_params():
    """thinking=False should call with_thinking("off"), which sets reasoning_effort=None.
    The OpenAIResponses provider handles this by omitting reasoning from the request."""
    provider = LLMProvider(
        type="openai_responses",
        base_url="https://openrouter.ai/api/v1",
        api_key=SecretStr("test-key"),
    )
    model = LLMModel(
        provider="openrouter_custom",
        model="minimax/minimax-m2.5",
        max_context_size=128000,
        capabilities=None,
    )

    llm = create_llm(provider, model, thinking=False)

    assert llm is not None
    assert isinstance(llm.chat_provider, OpenAIResponses)
    # with_thinking("off") sets reasoning_effort=None in generation kwargs,
    # but generate() will omit reasoning from the actual API request when effort is None.
    assert llm.chat_provider.model_parameters == snapshot(
        {
            "base_url": "https://openrouter.ai/api/v1/",
            "reasoning_effort": None,
        }
    )
