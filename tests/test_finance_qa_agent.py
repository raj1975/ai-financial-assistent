import pytest
from unittest.mock import MagicMock, patch
from src.agents.finance_qa_agent import FinanceQAAgent
from src.core.base_agent import DISCLAIMER


@pytest.fixture
def mock_llm():
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content="A stock is a share of ownership in a company.")
    return llm


@pytest.fixture
def agent(mock_llm):
    return FinanceQAAgent(llm=mock_llm)


class TestFinanceQAAgent:

    def test_name_and_description(self, agent):
        assert agent.name == "finance_qa"
        assert "financial education" in agent.description.lower()

    def test_system_prompt_contains_key_guidelines(self, agent):
        prompt = agent.system_prompt
        assert "education" in prompt.lower()
        assert "jargon" in prompt.lower()
        assert "investment advice" in prompt.lower()

    def test_process_returns_string(self, agent):
        result = agent.process("What is a stock?")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_process_appends_disclaimer(self, agent):
        result = agent.process("What is a bond?")
        assert DISCLAIMER in result

    def test_process_uses_provided_context(self, agent):
        context = "A stock represents ownership in a company."
        agent.process("What is a stock?", context=context)
        call_args = agent.llm.invoke.call_args[0][0]
        # Context should appear in the human message content
        human_message = call_args[-1]
        assert "ownership in a company" in human_message.content

    def test_process_with_conversation_history(self, agent):
        history = [
            ("user", "What is a stock?"),
            ("assistant", "A stock is a share of ownership in a company."),
        ]
        result = agent.process("What about bonds?", history=history)
        assert isinstance(result, str)
        # History messages should be passed to the LLM
        call_args = agent.llm.invoke.call_args[0][0]
        assert len(call_args) > 2  # system + 2 history + 1 new human

    def test_process_empty_query(self, agent):
        result = agent.process("")
        assert isinstance(result, str)

    def test_process_llm_failure_returns_fallback(self, agent):
        agent.llm.invoke.side_effect = Exception("API timeout")
        result = agent.process("What is compound interest?")
        assert "error" in result.lower() or "sorry" in result.lower()

    @patch("src.agents.finance_qa_agent.retrieve")
    @patch("src.agents.finance_qa_agent.format_context")
    def test_process_calls_rag_when_no_context(self, mock_format, mock_retrieve, agent):
        mock_retrieve.return_value = [{"chunk": "compound interest text", "source": "test"}]
        mock_format.return_value = "compound interest text"

        agent.process("What is compound interest?")

        mock_retrieve.assert_called_once_with("What is compound interest?")
        mock_format.assert_called_once()

    @patch("src.agents.finance_qa_agent.retrieve")
    def test_process_skips_rag_when_context_provided(self, mock_retrieve, agent):
        agent.process("What is a bond?", context="A bond is a loan to a company.")
        mock_retrieve.assert_not_called()
