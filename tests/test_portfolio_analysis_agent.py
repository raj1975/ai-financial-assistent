import pytest
from unittest.mock import MagicMock, patch
from src.agents.portfolio_analysis_agent import PortfolioAnalysisAgent
from src.utils.portfolio_calculator import Holding, calculate_metrics
from src.core.base_agent import DISCLAIMER


@pytest.fixture
def mock_llm():
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content="Your portfolio is well diversified.")
    return llm


@pytest.fixture
def agent(mock_llm):
    return PortfolioAnalysisAgent(llm=mock_llm)


@pytest.fixture
def mock_quotes():
    return [
        {"ticker": "AAPL", "price": 175.0, "name": "Apple Inc."},
        {"ticker": "MSFT", "price": 380.0, "name": "Microsoft Corporation"},
        {"ticker": "BND",  "price": 72.0,  "name": "Vanguard Total Bond Market ETF"},
    ]


# MCP is patched to return empty lists/dicts in all tests so agents fall back
# to the mocked direct tools — keeps tests pure (no subprocess, no network).
_PATCH_MCP = patch(
    "src.agents.portfolio_analysis_agent.mcp_get_multiple_prices",
    return_value=[],
)


class TestPortfolioCalculator:
    """Pure unit tests for portfolio_calculator — no mocking needed."""

    def test_calculate_metrics_basic(self):
        holdings = [
            Holding("AAPL", 10, 175.0, sector="Information Technology"),
            Holding("BND",  20, 72.0,  sector="Bond ETF"),
        ]
        metrics = calculate_metrics(holdings)
        assert metrics.total_value == pytest.approx(10 * 175.0 + 20 * 72.0)
        assert "Information Technology" in metrics.sector_allocations
        assert "Bond ETF" in metrics.sector_allocations

    def test_calculate_metrics_allocations_sum_to_100(self):
        holdings = [
            Holding("AAPL", 10, 175.0, sector="Information Technology"),
            Holding("MSFT",  5, 380.0, sector="Information Technology"),
            Holding("BND",  20,  72.0, sector="Bond ETF"),
        ]
        metrics = calculate_metrics(holdings)
        total_alloc = sum(metrics.allocations.values())
        assert total_alloc == pytest.approx(100.0, abs=0.1)

    def test_gain_loss_calculated_correctly(self):
        h = Holding("AAPL", 10, 200.0, purchase_price=150.0, sector="Information Technology")
        assert h.gain_loss == pytest.approx(500.0)
        assert h.gain_loss_pct == pytest.approx(33.33, abs=0.1)

    def test_zero_purchase_price_no_gain_loss(self):
        h = Holding("AAPL", 10, 200.0, purchase_price=0.0, sector="Information Technology")
        assert h.gain_loss == 0.0
        assert h.gain_loss_pct == 0.0

    def test_risk_level_conservative_when_mostly_bonds(self):
        holdings = [
            Holding("BND", 100, 72.0, sector="Bond ETF"),
            Holding("AAPL",  5, 175.0, sector="Information Technology"),
        ]
        metrics = calculate_metrics(holdings)
        assert metrics.risk_level == "Conservative"

    def test_risk_level_aggressive_when_all_equity(self):
        holdings = [
            Holding("AAPL", 10, 175.0, sector="Information Technology"),
            Holding("MSFT", 10, 380.0, sector="Information Technology"),
            Holding("NVDA", 10, 500.0, sector="Information Technology"),
        ]
        metrics = calculate_metrics(holdings)
        assert metrics.risk_level == "Aggressive"

    def test_diversification_improves_with_more_holdings(self):
        single = [Holding("AAPL", 10, 175.0, sector="Information Technology")]
        multi  = [
            Holding("AAPL", 10, 175.0, sector="Information Technology"),
            Holding("BND",  20,  72.0, sector="Bond ETF"),
            Holding("VNQ",  15,  85.0, sector="Real Estate ETF"),
            Holding("EFA",  10,  70.0, sector="International ETF"),
        ]
        score_single = calculate_metrics(single).diversification_score
        score_multi  = calculate_metrics(multi).diversification_score
        assert score_multi > score_single

    def test_empty_holdings(self):
        metrics = calculate_metrics([])
        assert metrics.total_value == 0
        assert metrics.risk_level == "Unknown"


class TestPortfolioAnalysisAgent:

    def test_agent_identity(self, agent):
        assert agent.name == "portfolio_analysis"
        assert "portfolio" in agent.description.lower()

    def test_system_prompt_contains_key_guidelines(self, agent):
        assert "educational" in agent.system_prompt.lower()
        assert "sector" in agent.system_prompt.lower()

    @_PATCH_MCP
    @patch("src.agents.portfolio_analysis_agent.get_multiple_quotes")
    def test_process_with_valid_holdings(self, mock_quotes_tool, mock_mcp, agent, mock_quotes):
        # MCP returns [] so each ticker falls back to get_stock_quote via direct tool
        # Patch get_stock_quote (called per-ticker in fallback loop)
        with patch("src.agents.portfolio_analysis_agent.get_stock_quote") as mock_q:
            mock_q.invoke.side_effect = lambda args: next(
                (q for q in mock_quotes if q["ticker"] == args["ticker"]),
                {"ticker": args["ticker"], "error": "not found"},
            )
            result = agent.process("I have 10 AAPL, 5 MSFT, 20 BND")
        # Returns (text, metadata) tuple when holdings are found
        text = result[0] if isinstance(result, tuple) else result
        assert isinstance(text, str)
        assert DISCLAIMER in text

    @patch("src.agents.portfolio_analysis_agent.retrieve")
    @patch("src.agents.portfolio_analysis_agent.format_context")
    def test_process_without_holdings_uses_rag(self, mock_fmt, mock_retrieve, agent):
        mock_retrieve.return_value = []
        mock_fmt.return_value = ""
        result = agent.process("What is diversification?")
        mock_retrieve.assert_called_once()
        assert isinstance(result, str)

    @_PATCH_MCP
    @patch("src.agents.portfolio_analysis_agent.get_stock_quote")
    def test_process_all_prices_fail_returns_error(self, mock_quote_tool, mock_mcp, agent):
        # MCP returns [] → falls back to get_stock_quote → also returns error
        mock_quote_tool.invoke.return_value = {"ticker": "AAPL", "error": "Not found"}
        result = agent.process("I have 10 AAPL")
        assert "price" in result.lower() or "symbol" in result.lower() or "fetch" in result.lower()

    def test_parse_holdings_ticker_format(self, agent):
        holdings, _ = agent._parse_holdings("I have 10 AAPL and 5 MSFT")
        tickers = {h["ticker"] for h in holdings}
        assert "AAPL" in tickers
        assert "MSFT" in tickers

    def test_parse_holdings_company_name(self, agent):
        # "Apple" → company name resolver → "AAPL"
        # _resolve_identifier now checks original case so "Apple" is not
        # treated as a 5-char ticker and fuzzy-corrected to "PPL".
        holdings, _ = agent._parse_holdings("I have 10 shares of Apple")
        tickers = {h["ticker"] for h in holdings}
        assert "AAPL" in tickers

    def test_parse_holdings_typo_correction(self, agent):
        holdings, corrections = agent._parse_holdings("I have 10 APPL")
        assert len(corrections) > 0 or any(h["ticker"] == "AAPL" for h in holdings)

    def test_parse_holdings_with_purchase_price(self, agent):
        holdings, _ = agent._parse_holdings("10 AAPL bought at $150")
        aapl = next((h for h in holdings if h["ticker"] == "AAPL"), None)
        assert aapl is not None
        assert aapl["purchase_price"] == pytest.approx(150.0)

    def test_parse_holdings_empty_text(self, agent):
        holdings, corrections = agent._parse_holdings("What is the S&P 500?")
        assert holdings == []

    @_PATCH_MCP
    @patch("src.agents.portfolio_analysis_agent.get_multiple_quotes")
    def test_process_appends_disclaimer(self, mock_quotes_tool, mock_mcp, agent, mock_quotes):
        with patch("src.agents.portfolio_analysis_agent.get_stock_quote") as mock_q:
            mock_q.invoke.side_effect = lambda args: next(
                (q for q in mock_quotes if q["ticker"] == args["ticker"]),
                {"ticker": args["ticker"], "error": "not found"},
            )
            result = agent.process("Analyse: 10 AAPL, 5 MSFT, 20 BND")
        text = result[0] if isinstance(result, tuple) else result
        assert DISCLAIMER in text

    @patch("src.agents.portfolio_analysis_agent.mcp_get_multiple_prices")
    def test_process_returns_tuple_with_tickers(self, mock_mcp, agent):
        """When holdings are parsed and priced, process() returns (text, {portfolio_tickers: [...]})."""
        # Give MCP valid data so at least one holding is priced → tuple return path
        mock_mcp.return_value = [
            {"ticker": "AAPL", "price": 175.0, "prev_close": 172.0, "name": "Apple Inc.",
             "change": 3.0, "change_pct": 1.74, "volume": 50_000_000, "currency": "USD"},
        ]
        result = agent.process("I have 10 AAPL")
        assert isinstance(result, tuple), "Expected (text, metadata) tuple when holdings are priced"
        text, meta = result
        assert DISCLAIMER in text
        assert "portfolio_tickers" in meta
        assert "AAPL" in meta["portfolio_tickers"]

    @patch("src.agents.portfolio_analysis_agent.mcp_get_multiple_prices")
    @patch("src.agents.portfolio_analysis_agent.get_stock_quote")
    def test_mcp_prices_used_when_available(self, mock_direct, mock_mcp, agent):
        """When MCP returns valid prices, the direct get_stock_quote tool is NOT called."""
        mock_mcp.return_value = [
            {"ticker": "AAPL", "price": 175.0, "name": "Apple Inc.",
             "prev_close": 172.0, "change": 3.0, "change_pct": 1.74,
             "volume": 50_000_000, "currency": "USD"},
        ]
        agent.process("I have 10 AAPL")
        # Direct tool should not have been called since MCP provided the price
        mock_direct.invoke.assert_not_called()
