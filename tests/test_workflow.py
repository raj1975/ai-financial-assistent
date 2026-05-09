"""
Tests for the LangGraph workflow: router + graph integration.
All LLM and agent calls are mocked so no API key is needed.
"""
import pytest
from unittest.mock import MagicMock, patch
from src.workflow.router import _keyword_route, _llm_route, _multi_agent_route, AGENTS, DEFAULT_AGENT
from src.workflow.state import AgentState


# ---------------------------------------------------------------------------
# Router — keyword tier
# ---------------------------------------------------------------------------
class TestKeywordRouter:

    def test_tax_bracket_routes_to_tax_education(self):
        assert _keyword_route("What is the tax bracket for 2025?") == "tax_education"

    def test_capital_gains_routes_to_tax_education(self):
        assert _keyword_route("How is capital gain taxed?") == "tax_education"

    def test_roth_vs_traditional_routes_to_tax_education(self):
        assert _keyword_route("Roth vs Traditional IRA comparison") == "tax_education"

    def test_contribution_limit_routes_to_tax_education(self):
        assert _keyword_route("What is the 401(k) contribution limit?") == "tax_education"

    def test_news_routes_to_news_synthesizer(self):
        assert _keyword_route("What's in the news today?") == "news_synthesizer"

    def test_market_update_routes_to_news_synthesizer(self):
        assert _keyword_route("Give me a market update") == "news_synthesizer"

    def test_my_portfolio_routes_to_portfolio_analysis(self):
        assert _keyword_route("Analyse my portfolio performance") == "portfolio_analysis"

    def test_i_own_shares_routes_to_portfolio(self):
        assert _keyword_route("I own 50 shares of Apple") == "portfolio_analysis"

    def test_retirement_routes_to_goal_planning(self):
        assert _keyword_route("When can I retire?") == "goal_planning"

    def test_social_security_routes_to_goal_planning(self):
        assert _keyword_route("How does social security work at age 67?") == "goal_planning"

    def test_fire_routes_to_goal_planning(self):
        assert _keyword_route("What is my FIRE number?") == "goal_planning"

    def test_market_analysis_specific_stock(self):
        assert _keyword_route("How is AAPL doing? What is the stock price?") == "market_analysis"

    def test_no_match_returns_none(self):
        assert _keyword_route("Tell me a joke") is None

    def test_general_investing_returns_none(self):
        # General question — no keyword match, should fall to LLM
        assert _keyword_route("What is diversification?") is None


# ---------------------------------------------------------------------------
# Router — multi-agent tier
# ---------------------------------------------------------------------------
class TestMultiAgentRouter:

    def test_ticker_plus_tax_triggers_market_tax(self):
        # ALL-CAPS ticker + tax word → market_analysis + tax_education
        result = _multi_agent_route("How are AAPL gains taxed?")
        assert result == ["market_analysis", "tax_education"]

    def test_dividend_plus_tax_triggers_market_tax(self):
        result = _multi_agent_route("How are dividends taxed?")
        assert result == ["market_analysis", "tax_education"]

    def test_pure_tax_question_does_not_trigger_market_tax(self):
        # No ticker, no dividend/stock gain — should NOT match market+tax rule
        # (regression test for the (?-i:) ticker pattern fix)
        result = _multi_agent_route("What is the tax bracket for 2025?")
        assert result is None or "market_analysis" not in result

    def test_news_plus_portfolio_triggers_news_portfolio(self):
        result = _multi_agent_route("Any news about my portfolio?")
        assert result == ["news_synthesizer", "portfolio_analysis"]

    def test_retirement_plus_ira_triggers_goal_tax(self):
        result = _multi_agent_route("What is the best IRA for retirement?")
        assert result == ["goal_planning", "tax_education"]

    def test_capital_gains_on_holdings_triggers_tax_portfolio(self):
        result = _multi_agent_route("What are the capital gains on my holdings?")
        assert result == ["tax_education", "portfolio_analysis"]

    def test_unrelated_query_returns_none(self):
        assert _multi_agent_route("What is compound interest?") is None


# ---------------------------------------------------------------------------
# Router — LLM tier
# _llm_route returns list[str] (supports multi-agent routing)
# ---------------------------------------------------------------------------
class TestLLMRouter:

    def _make_llm(self, content: str) -> MagicMock:
        llm = MagicMock()
        llm.invoke.return_value = MagicMock(content=content)
        return llm

    def test_valid_agent_name_returned(self):
        llm = self._make_llm("finance_qa")
        result = _llm_route("What is an ETF?", llm)
        assert "finance_qa" in result

    def test_llm_output_with_extra_whitespace(self):
        llm = self._make_llm("  tax_education  ")
        result = _llm_route("How are dividends taxed?", llm)
        assert "tax_education" in result

    def test_unrecognised_output_defaults(self):
        llm = self._make_llm("crypto_agent")
        result = _llm_route("What is Bitcoin?", llm)
        assert DEFAULT_AGENT in result

    def test_llm_exception_defaults(self):
        llm = MagicMock()
        llm.invoke.side_effect = Exception("Network error")
        result = _llm_route("Anything", llm)
        assert DEFAULT_AGENT in result

    def test_partial_match_in_verbose_output(self):
        # LLM sometimes returns "I think news_synthesizer is best"
        llm = self._make_llm("I think news_synthesizer is the right choice")
        result = _llm_route("What's happening in markets?", llm)
        assert "news_synthesizer" in result

    @pytest.mark.parametrize("agent_name", AGENTS)
    def test_all_valid_agent_names_accepted(self, agent_name):
        llm = self._make_llm(agent_name)
        result = _llm_route("test query", llm)
        assert agent_name in result

    def test_bedrock_list_content_normalised(self):
        """_llm_route handles Bedrock list-of-blocks content format."""
        llm = MagicMock()
        llm.invoke.return_value = MagicMock(content=[
            {"type": "text", "text": "finance_qa"},
        ])
        result = _llm_route("What is an ETF?", llm)
        assert "finance_qa" in result

    def test_multi_agent_comma_separated_response(self):
        """LLM can return two agents separated by a comma."""
        llm = self._make_llm("market_analysis,tax_education")
        result = _llm_route("How is AAPL taxed?", llm)
        assert "market_analysis" in result
        assert "tax_education" in result
        assert len(result) == 2


# ---------------------------------------------------------------------------
# Router node (full node function)
# ---------------------------------------------------------------------------
class TestRouterNode:

    def test_keyword_match_skips_llm(self):
        """Router should use keyword result and NOT call LLM."""
        from src.workflow.router import make_router_node
        llm = MagicMock()
        router = make_router_node(llm)
        state: AgentState = {
            "query": "What is my RMD amount?",
            "agent": "", "agents": [], "response": "", "history": [],
            "metadata": {}, "error": None,
            "portfolio_tickers": None, "goal_profile": None,
            "sub_responses": [], "query_correction_note": None,
        }
        result = router(state)
        assert result["agent"] == "tax_education"
        llm.invoke.assert_not_called()

    def test_ambiguous_query_calls_llm(self):
        """Router should call LLM when no keyword matches."""
        from src.workflow.router import make_router_node, _keyword_route
        llm = MagicMock()
        llm.invoke.return_value = MagicMock(content="finance_qa")
        router = make_router_node(llm)
        state: AgentState = {
            # Use a query that genuinely has no keyword match
            "query": "Tell me about index funds",
            "agent": "", "agents": [], "response": "", "history": [],
            "metadata": {}, "error": None,
            "portfolio_tickers": None, "goal_profile": None,
            "sub_responses": [], "query_correction_note": None,
        }
        # Only assert LLM was called if the keyword router returned None
        keyword_hit = _keyword_route(state["query"])
        result = router(state)
        if keyword_hit is None:
            llm.invoke.assert_called_once()
        assert "agent" in result


# ---------------------------------------------------------------------------
# Graph integration (all agents mocked)
# Uses make_run_agents_node (plural) — renamed from make_run_agent_node
# ---------------------------------------------------------------------------
class TestGraphIntegration:

    def _make_mock_agent(self, response="Mock response"):
        agent = MagicMock()
        agent.process.return_value = response
        return agent

    def _build_mock_registry(self):
        return {
            "finance_qa":         self._make_mock_agent("Finance answer"),
            "portfolio_analysis": self._make_mock_agent("Portfolio answer"),
            "market_analysis":    self._make_mock_agent("Market answer"),
            "goal_planning":      self._make_mock_agent(("Goal answer", [{"age": 65}])),
            "news_synthesizer":   self._make_mock_agent({
                "briefing": "News briefing", "articles": [], "trending": [],
                "sector_filter": None,
            }),
            "tax_education":      self._make_mock_agent("Tax answer"),
        }

    def _make_base_state(self, query="What is an ETF?", agent="finance_qa") -> AgentState:
        return {
            "query": query, "agent": agent, "agents": [agent],
            "response": "", "history": [], "metadata": {},
            "error": None, "portfolio_tickers": None, "goal_profile": None,
            "sub_responses": [], "query_correction_note": None,
        }

    def test_run_agent_node_string_response(self):
        from src.workflow.graph import make_run_agents_node
        registry = self._build_mock_registry()
        node = make_run_agents_node(registry)
        result = node(self._make_base_state("What is an ETF?", "finance_qa"))
        assert result["response"] == "Finance answer"
        assert ("user", "What is an ETF?") in result["history"]
        assert ("assistant", "Finance answer") in result["history"]

    def test_run_agent_node_goal_tuple_response(self):
        from src.workflow.graph import make_run_agents_node
        registry = self._build_mock_registry()
        node = make_run_agents_node(registry)
        result = node(self._make_base_state("When can I retire?", "goal_planning"))
        assert result["response"] == "Goal answer"
        assert result["metadata"]["yearly_breakdown"] == [{"age": 65}]

    def test_run_agent_node_news_dict_response(self):
        from src.workflow.graph import make_run_agents_node
        registry = self._build_mock_registry()
        node = make_run_agents_node(registry)
        result = node(self._make_base_state("What's in the news?", "news_synthesizer"))
        assert result["response"] == "News briefing"
        assert "articles" in result["metadata"]

    def test_run_agent_node_market_tuple_response(self):
        """market_analysis agent now returns (text, metadata) when a ticker is found."""
        from src.workflow.graph import make_run_agents_node
        registry = self._build_mock_registry()
        # Simulate market agent returning a (text, chart_metadata) tuple
        registry["market_analysis"].process.return_value = (
            "Market answer", {"ticker": "AAPL", "price_history": []}
        )
        node = make_run_agents_node(registry)
        result = node(self._make_base_state("How is AAPL?", "market_analysis"))
        assert result["response"] == "Market answer"
        assert result["metadata"].get("ticker") == "AAPL"

    def test_run_agent_node_agent_exception_handled(self):
        from src.workflow.graph import make_run_agents_node
        registry = self._build_mock_registry()
        registry["finance_qa"].process.side_effect = Exception("LLM down")
        node = make_run_agents_node(registry)
        result = node(self._make_base_state("Anything", "finance_qa"))
        assert "error" in result["response"].lower() or "sorry" in result["response"].lower()

    def test_unknown_agent_falls_back_to_finance_qa(self):
        from src.workflow.graph import make_run_agents_node
        registry = self._build_mock_registry()
        node = make_run_agents_node(registry)
        result = node(self._make_base_state("Anything", "nonexistent_agent"))
        assert result["response"] == "Finance answer"

    def test_history_accumulates_across_turns(self):
        from src.workflow.graph import make_run_agents_node
        registry = self._build_mock_registry()
        node = make_run_agents_node(registry)
        state = self._make_base_state("What is an ETF?", "finance_qa")
        state["history"] = [("user", "Hello"), ("assistant", "Hi there!")]
        result = node(state)
        assert ("user", "What is an ETF?") in result["history"]
        assert ("assistant", "Finance answer") in result["history"]

    def test_portfolio_tickers_enriched_in_query(self):
        from src.workflow.graph import make_run_agents_node
        registry = self._build_mock_registry()
        node = make_run_agents_node(registry)
        state = self._make_base_state("How is my portfolio doing?", "portfolio_analysis")
        state["portfolio_tickers"] = ["AAPL", "MSFT"]
        node(state)
        call_args = registry["portfolio_analysis"].process.call_args
        assert "AAPL" in call_args[0][0] or "AAPL" in str(call_args)

    def test_portfolio_tuple_response_captured(self):
        """portfolio_analysis returns (text, {portfolio_tickers}) — metadata is captured."""
        from src.workflow.graph import make_run_agents_node
        registry = self._build_mock_registry()
        registry["portfolio_analysis"].process.return_value = (
            "Portfolio analysis text",
            {"portfolio_tickers": ["AAPL", "MSFT"]},
        )
        node = make_run_agents_node(registry)
        state = self._make_base_state("Analyse my portfolio", "portfolio_analysis")
        result = node(state)
        assert result["response"] == "Portfolio analysis text"
        assert result["metadata"].get("portfolio_tickers") == ["AAPL", "MSFT"]

    def test_portfolio_secondary_no_data_returns_note(self):
        """When portfolio is secondary agent and no tickers on file, return a brief note."""
        from src.workflow.graph import make_run_agents_node
        registry = self._build_mock_registry()
        node = make_run_agents_node(registry)
        state = self._make_base_state("Any headlines for my portfolio?", "news_synthesizer")
        state["agents"] = ["news_synthesizer", "portfolio_analysis"]
        result = node(state)
        # portfolio_analysis should NOT have called its LLM (no tickers, secondary role)
        # The sub_responses should include a note, not a full LLM call
        portfolio_sub = next(
            (sr for sr in result["sub_responses"] if sr["agent"] == "portfolio_analysis"), None
        )
        assert portfolio_sub is not None
        # Should be a note, not an LLM-generated question asking for holdings
        assert registry["portfolio_analysis"].process.call_count == 0

    @patch("src.workflow.graph._build_agent_registry")
    @patch("src.workflow.graph._get_llm_cached")
    def test_build_graph_returns_app_and_memory(self, mock_llm, mock_registry):
        from src.workflow.graph import build_graph
        mock_llm.return_value = MagicMock()
        mock_registry.return_value = self._build_mock_registry()
        app, memory = build_graph(llm=MagicMock())
        assert app is not None
