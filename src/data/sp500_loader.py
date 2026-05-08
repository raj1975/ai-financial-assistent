"""
S&P 500 ticker lookup utilities.

Provides:
  - Ticker validation against the S&P 500 list
  - Company name → ticker resolution (e.g., "Apple" → "AAPL")
  - Fuzzy correction for mistyped tickers (e.g., "APPL" → "AAPL")
  - Sector / sub-industry lookup for a given ticker
"""
import difflib
import logging
import pandas as pd
from functools import lru_cache
from pathlib import Path

log = logging.getLogger(__name__)

_CSV_PATH = Path(__file__).parent / "sp500_tickers.csv"

# Known non-S&P tickers we still want sector/type data for
_EXTRA_ASSETS = {
    "BND":  ("Bond ETF", "US Aggregate Bond"),
    "AGG":  ("Bond ETF", "US Aggregate Bond"),
    "TLT":  ("Bond ETF", "US Long-Term Treasury"),
    "SHY":  ("Bond ETF", "US Short-Term Treasury"),
    "IEF":  ("Bond ETF", "US Intermediate Treasury"),
    "LQD":  ("Bond ETF", "Investment Grade Corporate Bond"),
    "HYG":  ("Bond ETF", "High Yield Corporate Bond"),
    "TIPS": ("Bond ETF", "Inflation-Protected Bond"),
    "VCIT": ("Bond ETF", "Intermediate Corporate Bond"),
    "VGIT": ("Bond ETF", "Intermediate Government Bond"),
    "VTI":  ("Equity ETF", "US Total Market"),
    "SPY":  ("Equity ETF", "S&P 500"),
    "IVV":  ("Equity ETF", "S&P 500"),
    "VOO":  ("Equity ETF", "S&P 500"),
    "QQQ":  ("Equity ETF", "NASDAQ-100"),
    "VT":   ("Equity ETF", "Global Total Market"),
    "ITOT": ("Equity ETF", "US Total Market"),
    "SCHB": ("Equity ETF", "US Total Market"),
    "VXUS": ("International ETF", "Ex-US Total Market"),
    "EFA":  ("International ETF", "Developed Markets"),
    "EEM":  ("International ETF", "Emerging Markets"),
    "VEA":  ("International ETF", "Developed Markets"),
    "VWO":  ("International ETF", "Emerging Markets"),
    "IEFA": ("International ETF", "Developed Markets"),
    "VNQ":  ("Real Estate ETF", "US REITs"),
    "SCHH": ("Real Estate ETF", "US REITs"),
    "IYR":  ("Real Estate ETF", "US Real Estate"),
    "GLD":  ("Commodity ETF", "Gold"),
    "SLV":  ("Commodity ETF", "Silver"),
    "IAU":  ("Commodity ETF", "Gold"),
    "USO":  ("Commodity ETF", "Oil"),
}


@lru_cache(maxsize=1)
def _load_df() -> pd.DataFrame:
    """
    Loads the S&P 500 CSV once and caches it in memory.
    """
    if not _CSV_PATH.exists():
        log.warning(
            "sp500_tickers.csv not found. "
            "Run `python -m src.data.fetch_sp500` to download the full list."
        )
        return pd.DataFrame(columns=["ticker", "name", "sector", "sub_industry", "name_lower"])
    df = pd.read_csv(_CSV_PATH, dtype=str).fillna("")
    df["ticker"] = df["ticker"].str.upper().str.strip()
    df["name_lower"] = df["name"].str.lower().str.strip()
    return df


def is_sp500(ticker: str) -> bool:
    """
    Returns True if the ticker is in the S&P 500 list.
    """
    return ticker.upper() in set(_load_df()["ticker"].tolist())


def get_company_info(ticker: str) -> dict | None:
    """
    Returns metadata for a ticker: name, sector, sub_industry, in_sp500.
    Covers S&P 500 stocks plus common ETFs and bond funds.
    Returns None if completely unrecognised.
    """
    ticker = ticker.upper()
    df = _load_df()
    row = df[df["ticker"] == ticker]
    if not row.empty:
        r = row.iloc[0]
        return {
            "ticker": ticker,
            "name": r["name"],
            "sector": r["sector"],
            "sub_industry": r["sub_industry"],
            "in_sp500": True,
        }
    if ticker in _EXTRA_ASSETS:
        sector, sub_industry = _EXTRA_ASSETS[ticker]
        return {
            "ticker": ticker,
            "name": ticker,
            "sector": sector,
            "sub_industry": sub_industry,
            "in_sp500": False,
        }
    return None


def resolve_name_to_ticker(name: str) -> str | None:
    """
    Resolves a company name or partial name to its S&P 500 ticker.
    Examples:
        "Apple"     → "AAPL"
        "Microsoft" → "MSFT"
        "amazon"    → "AMZN"
    Returns None if no confident match is found.
    """
    name_lower = name.lower().strip()
    df = _load_df()
    if df.empty:
        return None

    # 1. Exact match
    exact = df[df["name_lower"] == name_lower]
    if not exact.empty:
        return exact.iloc[0]["ticker"]

    # 2. Contains match (e.g., "apple" in "Apple Inc.")
    partial = df[df["name_lower"].str.contains(name_lower, regex=False)]
    if len(partial) == 1:
        return partial.iloc[0]["ticker"]
    if len(partial) > 1:
        # Prefer shortest name (most specific match)
        return partial.loc[partial["name"].str.len().idxmin(), "ticker"]

    # 3. Fuzzy match
    matches = difflib.get_close_matches(
        name_lower, df["name_lower"].tolist(), n=1, cutoff=0.6
    )
    if matches:
        row = df[df["name_lower"] == matches[0]]
        return row.iloc[0]["ticker"] if not row.empty else None

    return None


def suggest_ticker_correction(ticker: str) -> str | None:
    """
    Suggests the closest valid ticker for a likely mistype.
    Examples:
        "APPL"  → "AAPL"
        "GOOGEL" → "GOOGL"
    Returns None if no close match found.
    """
    ticker = ticker.upper()
    all_tickers = list(set(_load_df()["ticker"].tolist()) | set(_EXTRA_ASSETS.keys()))
    matches = difflib.get_close_matches(ticker, all_tickers, n=1, cutoff=0.7)
    return matches[0] if matches else None


def get_sector(ticker: str) -> str:
    """Returns the sector for a ticker, or 'Unknown'."""
    info = get_company_info(ticker)
    return info["sector"] if info else "Unknown"
