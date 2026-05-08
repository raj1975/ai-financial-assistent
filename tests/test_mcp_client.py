"""
Unit tests for the Finance MCP client helpers.

The MCP subprocess is never started — we patch `_ensure_client` to return
a fake tool registry, keeping tests fast and offline.
"""
import pytest
from unittest.mock import MagicMock, patch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_tool(return_value: dict):
    """Creates a mock LangChain tool that returns return_value from ainvoke."""
    import asyncio

    async def _ainvoke(args):
        # langchain-mcp-adapters 0.1+ returns list of content blocks
        import json
        return [{"type": "text", "text": json.dumps(return_value)}]

    tool = MagicMock()
    tool.ainvoke = _ainvoke
    return tool


def _make_registry(overrides: dict = None) -> dict:
    registry = {
        "get_live_price": _make_tool({
            "ticker": "AAPL", "name": "Apple Inc.", "price": 175.0,
            "prev_close": 172.0, "change": 3.0, "change_pct": 1.74,
            "volume": 50_000_000, "currency": "USD",
        }),
        "get_stock_quote_extended": _make_tool({
            "ticker": "AAPL", "price": 175.0, "change_pct": 1.74,
            "week_52_high": 198.0, "week_52_low": 124.0,
            "pe_ratio": 28.5, "beta": 1.2, "sector": "Information Technology",
        }),
        "get_exchange_rate": _make_tool({
            "from_code": "USD", "to_code": "INR",
            "pair": "USD/INR", "rate": 83.5,
            "label": "1 USD = 83.5000 INR", "note": "Live rate",
        }),
        "convert_currency": _make_tool({
            "from_code": "USD", "to_code": "INR", "rate": 83.5,
            "amount": 100.0, "converted_amount": 8350.0,
            "label": "100.00 USD = 8350.0000 INR",
        }),
    }
    if overrides:
        registry.update(overrides)
    return registry


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestMCPClientHelpers:

    def test_mcp_get_live_price_returns_dict(self):
        from src.mcp_server.client import mcp_get_live_price
        with patch("src.mcp_server.client._ensure_client", return_value=_make_registry()):
            result = mcp_get_live_price("AAPL")
        assert result["ticker"] == "AAPL"
        assert result["price"] == 175.0

    def test_mcp_get_stock_quote_extended_returns_dict(self):
        from src.mcp_server.client import mcp_get_stock_quote_extended
        with patch("src.mcp_server.client._ensure_client", return_value=_make_registry()):
            result = mcp_get_stock_quote_extended("AAPL")
        assert result["week_52_high"] == 198.0
        assert result["pe_ratio"] == pytest.approx(28.5)

    def test_mcp_get_exchange_rate_returns_dict(self):
        from src.mcp_server.client import mcp_get_exchange_rate
        with patch("src.mcp_server.client._ensure_client", return_value=_make_registry()):
            result = mcp_get_exchange_rate("USD", "INR")
        assert result["from_code"] == "USD"
        assert result["to_code"] == "INR"
        assert result["rate"] == pytest.approx(83.5)

    def test_mcp_convert_currency_returns_dict(self):
        from src.mcp_server.client import mcp_convert_currency
        with patch("src.mcp_server.client._ensure_client", return_value=_make_registry()):
            result = mcp_convert_currency(100.0, "USD", "INR")
        assert result["converted_amount"] == pytest.approx(8350.0)
        assert "USD" in result["label"]

    def test_mcp_get_multiple_prices_returns_list(self):
        from src.mcp_server.client import mcp_get_multiple_prices
        with patch("src.mcp_server.client._ensure_client", return_value=_make_registry()):
            results = mcp_get_multiple_prices(["AAPL", "MSFT"])
        assert len(results) == 2
        assert results[0]["ticker"] == "AAPL"

    def test_missing_tool_returns_empty_dict(self):
        from src.mcp_server.client import mcp_get_live_price
        # Registry without get_live_price simulates partial MCP failure
        with patch("src.mcp_server.client._ensure_client", return_value={}):
            result = mcp_get_live_price("AAPL")
        assert result == {}

    def test_init_failed_flag_returns_empty(self):
        """When MCP init permanently failed, helpers return {} without retrying."""
        import src.mcp_server.client as client_mod
        original = client_mod._init_failed
        try:
            client_mod._init_failed = True
            from src.mcp_server.client import mcp_get_live_price
            result = mcp_get_live_price("AAPL")
            assert result == {}
        finally:
            client_mod._init_failed = original

    def test_tool_exception_returns_empty(self):
        """If a tool call raises, the helper returns {} (no crash)."""
        from src.mcp_server.client import mcp_get_exchange_rate

        async def _bad_ainvoke(args):
            raise RuntimeError("MCP transport error")

        bad_tool = MagicMock()
        bad_tool.ainvoke = _bad_ainvoke
        registry = _make_registry({"get_exchange_rate": bad_tool})

        with patch("src.mcp_server.client._ensure_client", return_value=registry):
            result = mcp_get_exchange_rate("USD", "INR")
        assert result == {}
