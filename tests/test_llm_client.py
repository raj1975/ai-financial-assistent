"""
Tests for the LLM client factory (src/core/llm_client.py).

Verifies that get_llm() instantiates the correct LangChain class for each
provider and raises on unsupported providers. All third-party constructors
are patched so no API key, AWS credentials, or network access is needed.
"""
import pytest
from unittest.mock import MagicMock, patch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_cfg(model="test-model", max_tokens=512, temperature=0.5, region="us-east-1"):
    return {"model": model, "max_tokens": max_tokens, "temperature": temperature, "region": region}


# ---------------------------------------------------------------------------
# Provider: anthropic
# ---------------------------------------------------------------------------

class TestAnthropicProvider:

    @patch("src.core.llm_client.get_api_key", return_value="sk-ant-test")
    @patch("src.core.llm_client.get_llm_config", return_value=_make_cfg())
    @patch("src.core.llm_client.get_llm_provider", return_value="anthropic")
    def test_anthropic_instantiates_chat_anthropic(self, mock_provider, mock_cfg, mock_key):
        mock_cls = MagicMock()
        with patch("langchain_anthropic.ChatAnthropic", mock_cls):
            from src.core.llm_client import get_llm
            get_llm()
        mock_cls.assert_called_once_with(
            model="test-model",
            max_tokens=512,
            temperature=0.5,
            anthropic_api_key="sk-ant-test",
        )

    @patch("src.core.llm_client.get_api_key", return_value="sk-ant-test")
    @patch("src.core.llm_client.get_llm_config", return_value=_make_cfg())
    @patch("src.core.llm_client.get_llm_provider", return_value="anthropic")
    def test_anthropic_returns_llm_instance(self, mock_provider, mock_cfg, mock_key):
        mock_instance = MagicMock()
        with patch("langchain_anthropic.ChatAnthropic", return_value=mock_instance):
            from src.core.llm_client import get_llm
            result = get_llm()
        assert result is mock_instance


# ---------------------------------------------------------------------------
# Provider: google
# ---------------------------------------------------------------------------

class TestGoogleProvider:

    @patch("src.core.llm_client.get_api_key", return_value="goog-key")
    @patch("src.core.llm_client.get_llm_config", return_value=_make_cfg())
    @patch("src.core.llm_client.get_llm_provider", return_value="google")
    def test_google_instantiates_chat_google(self, mock_provider, mock_cfg, mock_key):
        mock_cls = MagicMock()
        with patch("langchain_google_genai.ChatGoogleGenerativeAI", mock_cls):
            from src.core.llm_client import get_llm
            get_llm()
        mock_cls.assert_called_once_with(
            model="test-model",
            max_output_tokens=512,
            temperature=0.5,
            google_api_key="goog-key",
        )


# ---------------------------------------------------------------------------
# Provider: bedrock
# ---------------------------------------------------------------------------

class TestBedrockProvider:

    @patch("src.core.llm_client.get_llm_config", return_value=_make_cfg(region="us-east-1"))
    @patch("src.core.llm_client.get_llm_provider", return_value="bedrock")
    def test_bedrock_instantiates_chat_bedrock_converse(self, mock_provider, mock_cfg):
        mock_cls = MagicMock()
        with patch("langchain_aws.ChatBedrockConverse", mock_cls):
            from src.core.llm_client import get_llm
            get_llm()
        mock_cls.assert_called_once_with(
            model="test-model",
            max_tokens=512,
            temperature=0.5,
            region_name="us-east-1",
        )

    @patch("src.core.llm_client.get_llm_config", return_value=_make_cfg(region="eu-west-1"))
    @patch("src.core.llm_client.get_llm_provider", return_value="bedrock")
    def test_bedrock_uses_config_region(self, mock_provider, mock_cfg):
        mock_cls = MagicMock()
        with patch("langchain_aws.ChatBedrockConverse", mock_cls):
            from src.core.llm_client import get_llm
            get_llm()
        _, kwargs = mock_cls.call_args
        assert kwargs["region_name"] == "eu-west-1"

    @patch("src.core.llm_client.get_llm_config", return_value={"model": "m", "max_tokens": 1, "temperature": 0})
    @patch("src.core.llm_client.get_llm_provider", return_value="bedrock")
    def test_bedrock_defaults_region_to_us_east_1(self, mock_provider, mock_cfg):
        """When config has no 'region' key, falls back to us-east-1."""
        mock_cls = MagicMock()
        with patch("langchain_aws.ChatBedrockConverse", mock_cls):
            from src.core.llm_client import get_llm
            get_llm()
        _, kwargs = mock_cls.call_args
        assert kwargs["region_name"] == "us-east-1"


# ---------------------------------------------------------------------------
# Unsupported provider
# ---------------------------------------------------------------------------

class TestUnsupportedProvider:

    @patch("src.core.llm_client.get_llm_config", return_value=_make_cfg())
    @patch("src.core.llm_client.get_llm_provider", return_value="openai")
    def test_unknown_provider_raises_value_error(self, mock_provider, mock_cfg):
        from src.core.llm_client import get_llm
        with pytest.raises(ValueError, match="Unsupported LLM provider"):
            get_llm()

    @patch("src.core.llm_client.get_llm_config", return_value=_make_cfg())
    @patch("src.core.llm_client.get_llm_provider", return_value="")
    def test_empty_provider_raises_value_error(self, mock_provider, mock_cfg):
        from src.core.llm_client import get_llm
        with pytest.raises(ValueError):
            get_llm()
