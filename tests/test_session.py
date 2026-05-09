"""
Tests for portfolio persistence helpers in session.py:
  load_portfolio, save_portfolio, clear_portfolio_file.

These functions are pure file I/O and do not depend on Streamlit session state,
so they can be tested without any Streamlit mocking.
"""
import json
import pytest
from pathlib import Path
from unittest.mock import patch

import src.web_app.session as session_module
from src.web_app.session import load_portfolio, save_portfolio, clear_portfolio_file


@pytest.fixture(autouse=True)
def patch_portfolio_file(tmp_path):
    """Redirect the portfolio file path to a temp directory for every test."""
    fake_path = tmp_path / "portfolio.json"
    with patch.object(session_module, "_PORTFOLIO_FILE", fake_path):
        yield fake_path


# ---------------------------------------------------------------------------
# load_portfolio
# ---------------------------------------------------------------------------

class TestLoadPortfolio:

    def test_returns_none_when_file_missing(self, patch_portfolio_file):
        assert load_portfolio() is None

    def test_returns_data_when_file_exists(self, patch_portfolio_file):
        data = {"tickers": ["AAPL", "MSFT"], "holdings": [{"ticker": "AAPL", "shares": 10}]}
        patch_portfolio_file.write_text(json.dumps(data))
        result = load_portfolio()
        assert result is not None
        assert result["tickers"] == ["AAPL", "MSFT"]
        assert len(result["holdings"]) == 1

    def test_returns_none_when_tickers_empty(self, patch_portfolio_file):
        data = {"tickers": [], "holdings": []}
        patch_portfolio_file.write_text(json.dumps(data))
        assert load_portfolio() is None

    def test_returns_none_on_corrupt_json(self, patch_portfolio_file):
        patch_portfolio_file.write_text("not valid json {{{")
        assert load_portfolio() is None

    def test_returns_none_on_missing_tickers_key(self, patch_portfolio_file):
        patch_portfolio_file.write_text(json.dumps({"holdings": []}))
        assert load_portfolio() is None


# ---------------------------------------------------------------------------
# save_portfolio
# ---------------------------------------------------------------------------

class TestSavePortfolio:

    def test_file_created_with_correct_data(self, patch_portfolio_file):
        tickers = ["AAPL", "TSLA"]
        holdings = [{"ticker": "AAPL", "shares": 5, "purchase_price": 150.0}]
        save_portfolio(tickers, holdings)
        assert patch_portfolio_file.exists()
        saved = json.loads(patch_portfolio_file.read_text())
        assert saved["tickers"] == tickers
        assert saved["holdings"] == holdings

    def test_save_then_load_round_trip(self, patch_portfolio_file):
        tickers = ["NVDA", "BND"]
        holdings = [{"ticker": "NVDA", "shares": 3, "purchase_price": 400.0, "sector": "Tech"}]
        save_portfolio(tickers, holdings)
        result = load_portfolio()
        assert result["tickers"] == tickers
        assert result["holdings"][0]["ticker"] == "NVDA"

    def test_save_overwrites_existing_file(self, patch_portfolio_file):
        save_portfolio(["AAPL"], [])
        save_portfolio(["MSFT"], [{"ticker": "MSFT", "shares": 10}])
        result = load_portfolio()
        assert result["tickers"] == ["MSFT"]

    def test_save_does_not_raise_on_unwritable_path(self, tmp_path):
        # Point to a path inside a non-existent directory — should silently pass
        bad_path = tmp_path / "nonexistent_dir" / "portfolio.json"
        with patch.object(session_module, "_PORTFOLIO_FILE", bad_path):
            save_portfolio(["AAPL"], [])   # should not raise


# ---------------------------------------------------------------------------
# clear_portfolio_file
# ---------------------------------------------------------------------------

class TestClearPortfolioFile:

    def test_removes_existing_file(self, patch_portfolio_file):
        patch_portfolio_file.write_text(json.dumps({"tickers": ["AAPL"], "holdings": []}))
        assert patch_portfolio_file.exists()
        clear_portfolio_file()
        assert not patch_portfolio_file.exists()

    def test_no_error_when_file_missing(self, patch_portfolio_file):
        assert not patch_portfolio_file.exists()
        clear_portfolio_file()   # should not raise

    def test_load_returns_none_after_clear(self, patch_portfolio_file):
        save_portfolio(["AAPL"], [{"ticker": "AAPL", "shares": 5}])
        clear_portfolio_file()
        assert load_portfolio() is None
