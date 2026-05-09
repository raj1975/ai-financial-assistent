"""
Tests for BaseAgent: message building, Bedrock content-list normalisation,
_safe_invoke error handling, and disclaimer appending.
Uses a concrete subclass since BaseAgent is abstract.
"""
import pytest
from unittest.mock import MagicMock
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from src.core.base_agent import BaseAgent, DISCLAIMER


# ---------------------------------------------------------------------------
# Minimal concrete subclass for testing
# ---------------------------------------------------------------------------

class _ConcreteAgent(BaseAgent):
    name = "test_agent"
    description = "test"

    @property
    def system_prompt(self) -> str:
        return "You are a test agent."

    def process(self, query: str, context: str = "", history: list = None) -> str:
        return self._safe_invoke(query, context, history)


@pytest.fixture
def mock_llm():
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content="Test response.")
    return llm


@pytest.fixture
def agent(mock_llm):
    return _ConcreteAgent(llm=mock_llm)


# ---------------------------------------------------------------------------
# _build_messages
# ---------------------------------------------------------------------------

class TestBuildMessages:

    def test_system_message_is_first(self, agent):
        messages = agent._build_messages("Hello")
        assert isinstance(messages[0], SystemMessage)
        assert "test agent" in messages[0].content.lower()

    def test_length_guideline_appended_to_system_prompt(self, agent):
        messages = agent._build_messages("Hello")
        assert "150" in messages[0].content or "concise" in messages[0].content.lower()

    def test_human_message_appended(self, agent):
        messages = agent._build_messages("What is an ETF?")
        assert isinstance(messages[-1], HumanMessage)
        assert "What is an ETF?" in messages[-1].content

    def test_history_injected_as_alternating_messages(self, agent):
        history = [("user", "Hello"), ("assistant", "Hi there!")]
        messages = agent._build_messages("Follow-up", history=history)
        # system, user(Hello), ai(Hi there!), user(Follow-up)
        assert isinstance(messages[1], HumanMessage)
        assert isinstance(messages[2], AIMessage)
        assert isinstance(messages[3], HumanMessage)

    def test_context_prepended_to_human_message(self, agent):
        messages = agent._build_messages("My question", context="Relevant context here.")
        human = messages[-1]
        assert "Relevant context here." in human.content
        assert "My question" in human.content

    def test_no_context_no_prefix(self, agent):
        messages = agent._build_messages("Simple question")
        assert "knowledge base" not in messages[-1].content.lower()


# ---------------------------------------------------------------------------
# _invoke — Bedrock content-list normalisation
# ---------------------------------------------------------------------------

class TestInvoke:

    def test_plain_string_content_returned_as_is(self, agent, mock_llm):
        mock_llm.invoke.return_value = MagicMock(content="Plain string response.")
        result = agent._invoke("Any query")
        assert result == "Plain string response."

    def test_bedrock_list_content_normalised(self, agent, mock_llm):
        """ChatBedrockConverse returns content as [{"type":"text","text":"..."}]."""
        mock_llm.invoke.return_value = MagicMock(content=[
            {"type": "text", "text": "First block."},
            {"type": "text", "text": " Second block."},
        ])
        result = agent._invoke("Any query")
        assert result == "First block.  Second block."

    def test_bedrock_list_with_non_text_blocks_skipped(self, agent, mock_llm):
        mock_llm.invoke.return_value = MagicMock(content=[
            {"type": "image", "data": "..."},
            {"type": "text", "text": "Text only."},
        ])
        result = agent._invoke("Any query")
        assert result == "Text only."

    def test_empty_list_content_returns_empty_string(self, agent, mock_llm):
        mock_llm.invoke.return_value = MagicMock(content=[])
        result = agent._invoke("Any query")
        assert result == ""


# ---------------------------------------------------------------------------
# _safe_invoke — error handling
# ---------------------------------------------------------------------------

class TestSafeInvoke:

    def test_returns_llm_response_on_success(self, agent, mock_llm):
        result = agent._safe_invoke("Test query")
        assert result == "Test response."

    def test_returns_fallback_on_exception(self, agent, mock_llm):
        mock_llm.invoke.side_effect = Exception("API down")
        result = agent._safe_invoke("Test query")
        assert "error" in result.lower() or "sorry" in result.lower()

    def test_fallback_includes_exception_type(self, agent, mock_llm):
        mock_llm.invoke.side_effect = ValueError("Bad input")
        result = agent._safe_invoke("Test query")
        assert "ValueError" in result


# ---------------------------------------------------------------------------
# add_disclaimer
# ---------------------------------------------------------------------------

class TestAddDisclaimer:

    def test_disclaimer_appended(self, agent):
        result = agent.add_disclaimer("Some response text.")
        assert result.endswith(DISCLAIMER)

    def test_disclaimer_text_contains_educational(self):
        assert "educational" in DISCLAIMER.lower()

    def test_disclaimer_text_contains_advisor(self):
        assert "financial advisor" in DISCLAIMER.lower()
