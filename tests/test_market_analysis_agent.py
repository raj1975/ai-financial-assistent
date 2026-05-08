import pytest
from unittest.mock import MagicMock, patch
from src.agents.market_analysis_agent import MarketAnalysisAgent
from src.core.base_agent import DISCLAIMER


@pytest.fixture
def mock_llm():
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(
        content="Apple is trading at $175, up 1.2% today."
    )
    return llm


@pytest.fixture
def agent(mock_llm):
    return MarketAnalysisAgent(llm=mock_llm)


@pytest.fixture
def mock_quote():
    return {
        "ticker": "AAPL",
        "name": "Apple Inc.",
        "price": 175.0,
        "change": 2.1,
        "change_pct": 1.22,
        "week_52_high": 198.0,
        "week_52_low": 124.0,
        "volume": 55_000_000,
    }


@pytest.fixture
def mock_fundamentals():
    return {
        "ticker": "AAPL",
        "sector": "Information Technology",
        "pe_ratio": 28.5,
        "beta": 1.2,
        "dividend_yield": 0.55,
        "description": "Apple Inc. designs and manufactures consumer electronics...",
    }


@pytest.fixture
def mock_history():
    return {
        "ticker": "AAPL",
        "period": "3mo",
        "period_return_pct": 8.4,
        "dates": ["2024-01-01", "2024-03-31"],
        "closes": [160.0, 175.0],
    }


@pytest.fixture
def mock_news():
    return {
        "ticker": "AAPL",
        "news": [
            {"title": "Apple hits record services revenue", "publisher": "Reuters", "link": ""},
        ],
    }


# Helper: patches that disable MCP so tests use mocked direct tools only
_NO_MCP = [
    patch("src.agents.market_analysis_agent.mcp_get_stock_quote_extended", return_value={}),
    patch("src.agents.market_analysis_agent.mcp_get_exchange_rate", return_value={}),
]


def _apply_no_mcp(func):
    """Decorator that stacks the two MCP no-op patches."""
    for p in reversed(_NO_MCP):
        func = p(func)
    return func


class TestMarketAnalysisAgent:

    def test_agent_identity(self, agent):
        assert agent.name == "market_analysis"
        assert "market" in agent.description.lower()

    def test_system_prompt_content(self, agent):
        prompt = agent.system_prompt
        assert "price" in prompt.lower()
        assert "never" in prompt.lower()  # never predict/recommend

    @patch("src.agents.market_analysis_agent.mcp_get_stock_quote_extended", return_value={})
    @patch("src.agents.market_analysis_agent.mcp_get_exchange_rate", return_value={})
    @patch("src.agents.market_analysis_agent.get_stock_quote")
    @patch("src.agents.market_analysis_agent.get_stock_fundamentals")
    @patch("src.agents.market_analysis_agent.get_price_history")
    @patch("src.agents.market_analysis_agent.get_market_news")
    @patch("src.agents.market_analysis_agent.get_indexes_for_ticker")
    def test_process_with_known_ticker(
        self, mock_idx, mock_news_tool, mock_hist_tool,
        mock_fund_tool, mock_quote_tool, _mcp_fx, _mcp_quote,
        agent, mock_quote, mock_fundamentals, mock_history, mock_news
    ):
        mock_quote_tool.invoke.return_value = mock_quote
        mock_fund_tool.invoke.return_value = mock_fundamentals
        mock_hist_tool.invoke.return_value = mock_history
        mock_news_tool.invoke.return_value = mock_news
        mock_idx.return_value = ["S&P 500", "Dow Jones", "NASDAQ-100"]

        result = agent.process("How is AAPL performing today?")

        # process() returns (text, metadata) when a ticker is found
        text = result[0] if isinstance(result, tuple) else result
        assert isinstance(text, str)
        assert DISCLAIMER in text
        # AAPL must have been fetched; other tickers may also be extracted from the query
        calls = [c.args[0] for c in mock_quote_tool.invoke.call_args_list]
        assert {"ticker": "AAPL"} in calls

    @patch("src.agents.market_analysis_agent.mcp_get_stock_quote_extended", return_value={})
    @patch("src.agents.market_analysis_agent.mcp_get_exchange_rate", return_value={})
    @patch("src.agents.market_analysis_agent.get_stock_quote")
    def test_process_market_overview_when_no_ticker(self, mock_quote_tool, _mcp_fx, _mcp_quote, agent):
        mock_quote_tool.invoke.return_value = {
            "ticker": "^GSPC", "name": "S&P 500", "price": 5000.0, "change_pct": 0.5
        }
        result = agent.process("How is the overall market doing?")
        # Broad overview query — no specific ticker extracted → returns plain str
        text = result[0] if isinstance(result, tuple) else result
        assert isinstance(text, str)
        assert DISCLAIMER in text

    @patch("src.agents.market_analysis_agent.mcp_get_stock_quote_extended", return_value={})
    @patch("src.agents.market_analysis_agent.mcp_get_exchange_rate", return_value={})
    @patch("src.agents.market_analysis_agent.get_stock_quote")
    @patch("src.agents.market_analysis_agent.get_stock_fundamentals")
    @patch("src.agents.market_analysis_agent.get_price_history")
    @patch("src.agents.market_analysis_agent.get_market_news")
    @patch("src.agents.market_analysis_agent.get_indexes_for_ticker")
    def test_process_appends_disclaimer(
        self, mock_idx, mock_news_tool, mock_hist_tool,
        mock_fund_tool, mock_quote_tool, _mcp_fx, _mcp_quote,
        agent, mock_quote, mock_fundamentals, mock_history, mock_news
    ):
        mock_quote_tool.invoke.return_value = mock_quote
        mock_fund_tool.invoke.return_value = mock_fundamentals
        mock_hist_tool.invoke.return_value = mock_history
        mock_news_tool.invoke.return_value = mock_news
        mock_idx.return_value = ["S&P 500"]

        result = agent.process("Tell me about AAPL")
        text = result[0] if isinstance(result, tuple) else result
        assert DISCLAIMER in text

    @patch("src.agents.market_analysis_agent.mcp_get_stock_quote_extended", return_value={})
    @patch("src.agents.market_analysis_agent.mcp_get_exchange_rate", return_value={})
    @patch("src.agents.market_analysis_agent.get_stock_quote")
    def test_process_llm_failure_returns_fallback(self, mock_q, _mcp_fx, _mcp_quote, agent):
        agent.llm.invoke.side_effect = Exception("API Error")
        mock_q.invoke.return_value = {"ticker": "AAPL", "error": "Not found"}
        result = agent.process("What is AAPL?")
        text = result[0] if isinstance(result, tuple) else result
        assert "error" in text.lower() or "sorry" in text.lower()

    @patch("src.agents.market_analysis_agent.mcp_get_stock_quote_extended", return_value={})
    @patch("src.agents.market_analysis_agent.mcp_get_exchange_rate", return_value={})
    @patch("src.agents.market_analysis_agent.get_stock_quote")
    @patch("src.agents.market_analysis_agent.get_stock_fundamentals")
    @patch("src.agents.market_analysis_agent.get_price_history")
    @patch("src.agents.market_analysis_agent.get_market_news")
    @patch("src.agents.market_analysis_agent.get_indexes_for_ticker")
    def test_process_returns_tuple_with_chart_metadata(
        self, mock_idx, mock_news_tool, mock_hist_tool,
        mock_fund_tool, mock_quote_tool, _mcp_fx, _mcp_quote,
        agent, mock_quote, mock_fundamentals, mock_history, mock_news
    ):
        """process() returns (text, metadata) for ticker queries — metadata feeds the chart panel."""
        mock_quote_tool.invoke.return_value = mock_quote
        mock_fund_tool.invoke.return_value = mock_fundamentals
        mock_hist_tool.invoke.return_value = mock_history
        mock_news_tool.invoke.return_value = mock_news
        mock_idx.return_value = ["S&P 500"]

        result = agent.process("How is AAPL doing?")
        assert isinstance(result, tuple), "Expected (text, metadata) tuple for ticker query"
        text, metadata = result
        assert DISCLAIMER in text
        assert metadata["ticker"] == "AAPL"
        assert "price_history" in metadata
        assert isinstance(metadata["price_history"], list)

    @patch("src.agents.market_analysis_agent.mcp_get_stock_quote_extended", return_value={})
    @patch("src.agents.market_analysis_agent.mcp_get_exchange_rate")
    def test_forex_query_uses_mcp_first(self, mock_mcp_fx, _mcp_quote, agent):
        """Forex queries prefer MCP get_exchange_rate; direct tool is fallback."""
        mock_mcp_fx.return_value = {
            "from_code": "USD", "to_code": "EUR",
            "pair": "USD/EUR", "rate": 0.92,
            "label": "1 USD = 0.9200 EUR",
            "note": "Live rate",
        }
        result = agent.process("What is the USD EUR exchange rate?")
        mock_mcp_fx.assert_called_once()
        text = result[0] if isinstance(result, tuple) else result
        assert isinstance(text, str)


class TestTickerExtraction:

    def test_extracts_uppercase_ticker(self, agent):
        tickers = agent._extract_tickers("How is MSFT doing?")
        assert "MSFT" in tickers

    def test_extracts_multiple_tickers(self, agent):
        tickers = agent._extract_tickers("Compare AAPL and MSFT")
        assert "AAPL" in tickers
        assert "MSFT" in tickers

    def test_ignores_common_words(self, agent):
        tickers = agent._extract_tickers("Do I need to buy OR sell?")
        assert "OR" not in tickers
        assert "DO" not in tickers

    def test_resolves_company_name(self, agent):
        tickers = agent._extract_tickers("How is Apple doing today?")
        assert "AAPL" in tickers

    def test_empty_query_returns_empty(self, agent):
        tickers = agent._extract_tickers("What is the stock market?")
        assert isinstance(tickers, list)


class TestMarketDataFormatting:

    def test_format_includes_price(self, agent):
        data = {
            "AAPL": {
                "quote": {"ticker": "AAPL", "name": "Apple Inc.", "price": 175.0,
                          "change_pct": 1.2, "week_52_low": 124.0, "week_52_high": 198.0,
                          "volume": 55000000},
                "fundamentals": {"sector": "IT", "pe_ratio": 28.5, "beta": 1.2,
                                 "dividend_yield": 0.55, "description": "Tech company"},
                "history_3m": {"period_return_pct": 8.4},
                "news": {"news": []},
                "indexes": ["S&P 500"],
            }
        }
        formatted = agent._format_market_data(data)
        assert "175.0" in formatted
        assert "Apple Inc." in formatted

    def test_format_handles_error_quote(self, agent):
        data = {
            "ZZZZ": {
                "quote": {"ticker": "ZZZZ", "error": "Symbol not found"},
            }
        }
        formatted = agent._format_market_data(data)
        assert "Error" in formatted

    def test_format_market_overview(self, agent):
        data = {
            "market_overview": {
                "S&P 500": {"price": 5000.0, "change_pct": 0.5},
                "Dow Jones": {"price": 39000.0, "change_pct": -0.2},
            }
        }
        formatted = agent._format_market_data(data)
        assert "S&P 500" in formatted
        assert "Dow Jones" in formatted


class TestBuildChartMetadata:

    def test_builds_price_history(self, agent):
        profile = {
            "quote": {"ticker": "AAPL", "price": 175.0, "pe_ratio": 28.5,
                      "week_52_high": 198.0, "week_52_low": 124.0, "market_cap": 2.8e12},
            "fundamentals": {"pe_ratio": 28.5, "sector": "IT"},
            "history_3m": {
                "dates": ["2024-01-01", "2024-03-31"],
                "closes": [160.0, 175.0],
            },
        }
        meta = agent._build_chart_metadata("AAPL", profile)
        assert meta["ticker"] == "AAPL"
        assert len(meta["price_history"]) == 2
        assert meta["price_history"][0] == {"date": "2024-01-01", "close": 160.0}

    def test_builds_fundamentals_row(self, agent):
        profile = {
            "quote": {"ticker": "AAPL", "price": 175.0, "pe_ratio": 28.5,
                      "week_52_high": 198.0, "week_52_low": 124.0, "market_cap": 2.8e12},
            "fundamentals": {"pe_ratio": 28.5, "sector": "IT"},
            "history_3m": {},
        }
        meta = agent._build_chart_metadata("AAPL", profile)
        assert "fundamentals" in meta
        assert "52w_high" in meta["fundamentals"]
        assert "52w_low" in meta["fundamentals"]

    def test_empty_profile_returns_ticker_only(self, agent):
        meta = agent._build_chart_metadata("AAPL", {})
        assert meta == {"ticker": "AAPL"}
