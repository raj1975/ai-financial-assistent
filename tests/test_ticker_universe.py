import pytest
from unittest.mock import patch
import pandas as pd
from src.data.ticker_universe import (
    get_company_info,
    resolve_name_to_ticker,
    suggest_ticker_correction,
    get_sector,
    is_in_universe,
    get_indexes_for_ticker,
    get_index_summary,
)

# Minimal fake universe for testing — avoids reading real CSV files
_FAKE_DF = pd.DataFrame([
    {"ticker": "AAPL", "name": "Apple Inc.",          "sector": "Information Technology", "sub_industry": "Hardware", "indexes": ["Dow Jones", "NASDAQ-100", "S&P 500"], "name_lower": "apple inc."},
    {"ticker": "MSFT", "name": "Microsoft Corporation","sector": "Information Technology", "sub_industry": "Software", "indexes": ["Dow Jones", "NASDAQ-100", "S&P 500"], "name_lower": "microsoft corporation"},
    {"ticker": "JPM",  "name": "JPMorgan Chase & Co.", "sector": "Financials",             "sub_industry": "Banks",    "indexes": ["Dow Jones", "S&P 500"],               "name_lower": "jpmorgan chase & co."},
    {"ticker": "NVDA", "name": "NVIDIA Corporation",   "sector": "Information Technology", "sub_industry": "Semiconductors", "indexes": ["NASDAQ-100", "S&P 500"],         "name_lower": "nvidia corporation"},
])


@pytest.fixture(autouse=True)
def patch_universe(monkeypatch):
    """Patch _load_universe to return a controlled fake DataFrame."""
    monkeypatch.setattr(
        "src.data.ticker_universe._load_universe",
        lambda: _FAKE_DF,
    )


class TestGetCompanyInfo:
    def test_known_sp500_ticker(self):
        info = get_company_info("AAPL")
        assert info["ticker"] == "AAPL"
        assert info["name"] == "Apple Inc."
        assert info["sector"] == "Information Technology"
        assert info["in_universe"] is True

    def test_case_insensitive(self):
        info = get_company_info("aapl")
        assert info is not None
        assert info["ticker"] == "AAPL"

    def test_known_etf_not_in_index(self):
        info = get_company_info("BND")
        assert info is not None
        assert info["sector"] == "Bond ETF"
        assert info["in_universe"] is False

    def test_unknown_ticker_returns_none(self):
        assert get_company_info("ZZZZ") is None

    def test_index_membership_multiple(self):
        info = get_company_info("AAPL")
        assert "S&P 500" in info["indexes"]
        assert "Dow Jones" in info["indexes"]
        assert "NASDAQ-100" in info["indexes"]

    def test_index_membership_single(self):
        info = get_company_info("NVDA")
        assert "NASDAQ-100" in info["indexes"]
        assert "Dow Jones" not in info["indexes"]


class TestResolveNameToTicker:
    def test_exact_name_match(self):
        assert resolve_name_to_ticker("Apple Inc.") == "AAPL"

    def test_partial_name_match(self):
        assert resolve_name_to_ticker("Apple") == "AAPL"

    def test_case_insensitive_name(self):
        assert resolve_name_to_ticker("microsoft") == "MSFT"

    def test_fuzzy_name_match(self):
        # "Microsft" is close enough to "Microsoft Corporation"
        result = resolve_name_to_ticker("Microsft Corporation")
        assert result == "MSFT"

    def test_unknown_name_returns_none(self):
        assert resolve_name_to_ticker("Nonexistent Company XYZ") is None


class TestSuggestTickerCorrection:
    def test_corrects_appl_to_aapl(self):
        result = suggest_ticker_correction("APPL")
        assert result == "AAPL"

    def test_corrects_googel_to_googl(self):
        # GOOGL not in fake df, but NVDA is — tests the mechanism
        result = suggest_ticker_correction("NVDAA")
        assert result == "NVDA"

    def test_correct_ticker_returns_itself(self):
        result = suggest_ticker_correction("MSFT")
        assert result == "MSFT"

    def test_completely_wrong_returns_none(self):
        result = suggest_ticker_correction("XXXXXXXXXX")
        assert result is None


class TestGetSector:
    def test_known_ticker(self):
        assert get_sector("AAPL") == "Information Technology"

    def test_unknown_ticker(self):
        assert get_sector("ZZZZ") == "Unknown"

    def test_etf_sector(self):
        assert get_sector("GLD") == "Commodity ETF"


class TestIsInUniverse:
    def test_sp500_ticker_is_in_universe(self):
        assert is_in_universe("AAPL") is True

    def test_etf_is_in_universe(self):
        assert is_in_universe("VOO") is True

    def test_unknown_ticker_not_in_universe(self):
        assert is_in_universe("ZZZZ") is False


class TestGetIndexesForTicker:
    def test_aapl_in_all_three_indexes(self):
        indexes = get_indexes_for_ticker("AAPL")
        assert "S&P 500" in indexes
        assert "Dow Jones" in indexes
        assert "NASDAQ-100" in indexes

    def test_nvda_not_in_dow(self):
        indexes = get_indexes_for_ticker("NVDA")
        assert "Dow Jones" not in indexes

    def test_unknown_ticker_empty_list(self):
        assert get_indexes_for_ticker("ZZZZ") == []
