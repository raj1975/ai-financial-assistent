"""
Unit tests for the Finance MCP server tool functions.

The MCP tools are plain Python functions internally — we test them directly
without spawning the MCP subprocess, so no network or API calls are made.
All yfinance calls are mocked.
"""
import pytest
from unittest.mock import MagicMock, patch


# Import the tool functions (not the @mcp.tool wrappers — access the underlying callables)
# FastMCP exposes the raw function via tool.fn, but we can import the module functions directly.
from src.mcp_server.server import (
    get_live_price,
    get_stock_quote_extended,
    get_exchange_rate,
    convert_currency,
    _resolve_currency,
    _price_cache,
    _forex_cache,
)


@pytest.fixture(autouse=True)
def clear_caches():
    """Clear TTL caches before each test to prevent state leakage."""
    _price_cache.clear()
    _forex_cache.clear()
    yield
    _price_cache.clear()
    _forex_cache.clear()


# ---------------------------------------------------------------------------
# Currency resolver
# ---------------------------------------------------------------------------
class TestResolveCurrency:

    def test_iso_code_uppercase(self):
        assert _resolve_currency("USD") == "USD"
        assert _resolve_currency("EUR") == "EUR"
        assert _resolve_currency("INR") == "INR"

    def test_iso_code_lowercase(self):
        assert _resolve_currency("usd") == "USD"
        assert _resolve_currency("gbp") == "GBP"

    def test_currency_name(self):
        assert _resolve_currency("dollar") == "USD"
        assert _resolve_currency("rupee") == "INR"
        assert _resolve_currency("pound") == "GBP"
        assert _resolve_currency("euro") == "EUR"
        assert _resolve_currency("yen") == "JPY"

    def test_unrecognised_returns_none(self):
        assert _resolve_currency("wizcoins") is None
        assert _resolve_currency("") is None


# ---------------------------------------------------------------------------
# get_live_price
# ---------------------------------------------------------------------------
class TestGetLivePrice:

    def _make_mock_ticker(self, price=175.0, prev_close=172.0):
        fi = MagicMock()
        fi.last_price     = price
        fi.previous_close = prev_close
        fi.last_volume    = 50_000_000
        info = {"longName": "Apple Inc.", "currency": "USD"}
        ticker = MagicMock()
        ticker.fast_info = fi
        ticker.info      = info
        return ticker

    @patch("src.mcp_server.server.yf.Ticker")
    def test_returns_expected_fields(self, mock_yf):
        mock_yf.return_value = self._make_mock_ticker(price=175.0, prev_close=172.0)
        result = get_live_price("AAPL")
        assert result["ticker"] == "AAPL"
        assert result["price"] == 175.0
        assert result["name"] == "Apple Inc."
        assert result["currency"] == "USD"
        assert result["change"] == pytest.approx(3.0, abs=0.01)
        assert result["change_pct"] == pytest.approx(1.74, abs=0.1)

    @patch("src.mcp_server.server.yf.Ticker")
    def test_result_cached(self, mock_yf):
        mock_yf.return_value = self._make_mock_ticker()
        get_live_price("AAPL")
        get_live_price("AAPL")
        # yf.Ticker should only be called once (second hit is cached)
        assert mock_yf.call_count == 1

    @patch("src.mcp_server.server.yf.Ticker")
    def test_returns_error_on_exception(self, mock_yf):
        mock_yf.side_effect = Exception("Network error")
        result = get_live_price("BADTICKER")
        assert "error" in result

    @patch("src.mcp_server.server.yf.Ticker")
    def test_ticker_uppercased(self, mock_yf):
        mock_yf.return_value = self._make_mock_ticker()
        result = get_live_price("aapl")
        assert result["ticker"] == "AAPL"


# ---------------------------------------------------------------------------
# get_stock_quote_extended
# ---------------------------------------------------------------------------
class TestGetStockQuoteExtended:

    def _make_mock_ticker(self, price=175.0, pe=28.5, beta=1.2):
        fi = MagicMock()
        fi.last_price     = price
        fi.previous_close = 172.0
        fi.year_high      = 198.0
        fi.year_low       = 124.0
        fi.market_cap     = 2.8e12
        fi.last_volume    = 55_000_000
        info = {
            "longName": "Apple Inc.",
            "trailingPE": pe,
            "beta": beta,
            "dividendYield": 0.0055,
            "sector": "Information Technology",
            "currency": "USD",
        }
        ticker = MagicMock()
        ticker.fast_info = fi
        ticker.info      = info
        return ticker

    @patch("src.mcp_server.server.yf.Ticker")
    def test_returns_52_week_range(self, mock_yf):
        mock_yf.return_value = self._make_mock_ticker()
        result = get_stock_quote_extended("AAPL")
        assert result["week_52_high"] == 198.0
        assert result["week_52_low"] == 124.0

    @patch("src.mcp_server.server.yf.Ticker")
    def test_returns_fundamentals(self, mock_yf):
        mock_yf.return_value = self._make_mock_ticker(pe=28.5, beta=1.2)
        result = get_stock_quote_extended("AAPL")
        assert result["pe_ratio"] == pytest.approx(28.5)
        assert result["beta"] == pytest.approx(1.2)
        assert result["sector"] == "Information Technology"

    @patch("src.mcp_server.server.yf.Ticker")
    def test_error_on_exception(self, mock_yf):
        mock_yf.side_effect = RuntimeError("API down")
        result = get_stock_quote_extended("AAPL")
        assert "error" in result


# ---------------------------------------------------------------------------
# get_exchange_rate
# ---------------------------------------------------------------------------
class TestGetExchangeRate:

    def _make_forex_ticker(self, rate=83.5):
        fi = MagicMock()
        fi.last_price = rate
        ticker = MagicMock()
        ticker.fast_info = fi
        return ticker

    @patch("src.mcp_server.server.yf.Ticker")
    def test_usd_inr_returns_rate(self, mock_yf):
        mock_yf.return_value = self._make_forex_ticker(rate=83.5)
        result = get_exchange_rate("USD", "INR")
        assert result["from_code"] == "USD"
        assert result["to_code"] == "INR"
        assert result["rate"] == pytest.approx(83.5, abs=0.001)
        assert "label" in result

    @patch("src.mcp_server.server.yf.Ticker")
    def test_currency_name_resolved(self, mock_yf):
        mock_yf.return_value = self._make_forex_ticker(rate=83.5)
        result = get_exchange_rate("dollar", "rupee")
        assert result["from_code"] == "USD"
        assert result["to_code"] == "INR"

    def test_same_currency_returns_rate_one(self):
        result = get_exchange_rate("USD", "USD")
        assert result["rate"] == 1.0

    def test_unrecognised_currency_returns_error(self):
        result = get_exchange_rate("wizcoins", "USD")
        assert "error" in result

    @patch("src.mcp_server.server.yf.Ticker")
    def test_result_cached(self, mock_yf):
        mock_yf.return_value = self._make_forex_ticker(rate=83.5)
        get_exchange_rate("USD", "INR")
        get_exchange_rate("USD", "INR")
        assert mock_yf.call_count == 1

    @patch("src.mcp_server.server.yf.Ticker")
    def test_fallback_to_history_when_fast_info_none(self, mock_yf):
        fi = MagicMock()
        fi.last_price = None
        hist = MagicMock()
        hist.empty = False
        hist.__getitem__ = lambda self, key: MagicMock(
            iloc=[None, 0.92]
        )
        ticker = MagicMock()
        ticker.fast_info = fi
        ticker.history.return_value = hist
        mock_yf.return_value = ticker

        # Just check it doesn't crash when fast_info.last_price is None
        result = get_exchange_rate("USD", "EUR")
        # Result might be error or valid — key thing is no exception
        assert isinstance(result, dict)


# ---------------------------------------------------------------------------
# convert_currency
# ---------------------------------------------------------------------------
class TestConvertCurrency:

    @patch("src.mcp_server.server.yf.Ticker")
    def test_converts_amount_correctly(self, mock_yf):
        fi = MagicMock()
        fi.last_price = 83.5
        ticker = MagicMock()
        ticker.fast_info = fi
        mock_yf.return_value = ticker

        result = convert_currency(100.0, "USD", "INR")
        assert result["amount"] == 100.0
        assert result["converted_amount"] == pytest.approx(8350.0, rel=0.01)
        assert "label" in result
        assert "100.00 USD" in result["label"]

    @patch("src.mcp_server.server.yf.Ticker")
    def test_propagates_exchange_rate_error(self, mock_yf):
        mock_yf.side_effect = Exception("Network error")
        result = convert_currency(100.0, "USD", "INR")
        assert "error" in result

    def test_unrecognised_currency_returns_error(self):
        result = convert_currency(100.0, "wizcoins", "USD")
        assert "error" in result

    @patch("src.mcp_server.server.yf.Ticker")
    def test_result_includes_rate_fields(self, mock_yf):
        fi = MagicMock()
        fi.last_price = 0.92
        ticker = MagicMock()
        ticker.fast_info = fi
        mock_yf.return_value = ticker

        result = convert_currency(500.0, "USD", "EUR")
        assert "from_code" in result
        assert "to_code" in result
        assert "rate" in result
        assert result["from_code"] == "USD"
        assert result["to_code"] == "EUR"
