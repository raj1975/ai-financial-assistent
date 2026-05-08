"""
Unified ticker universe covering S&P 500, Dow Jones 30, and NASDAQ-100.

Provides:
  - Ticker validation across all three indexes
  - Company name → ticker resolution with fuzzy matching
  - Typo correction for mistyped tickers
  - Sector / sub-industry / index membership lookup
"""
import difflib
import logging
import pandas as pd
from functools import lru_cache
from pathlib import Path

log = logging.getLogger(__name__)

_DATA_DIR = Path(__file__).parent

_INDEX_FILES = {
    "S&P 500":    _DATA_DIR / "sp500_tickers.csv",
    "Dow Jones":  _DATA_DIR / "dow30_tickers.csv",
    "NASDAQ-100": _DATA_DIR / "nasdaq100_tickers.csv",
}

# Well-known non-index tickers: ETFs, bond funds, etc.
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
    "DIA":  ("Equity ETF", "Dow Jones Industrial Average"),          # SPDR DJIA ETF
    "DJIA": ("Equity ETF", "Dow Jones Industrial Average"),          # Global X DJIA ETF
    "DDM":  ("Equity ETF", "Dow Jones Industrial Average 2x Bull"),  # ProShares Ultra Dow30
    "DOG":  ("Equity ETF", "Dow Jones Industrial Average Inverse"),  # ProShares Short Dow30
    "DXD":  ("Equity ETF", "Dow Jones Industrial Average 2x Bear"),  # ProShares UltraShort Dow30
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
def _load_universe() -> pd.DataFrame:
    """
    Loads all index CSVs, tags each row with its index memberships,
    deduplicates by ticker (a ticker can appear in multiple indexes),
    and caches the result.
    """
    frames = []
    for index_name, path in _INDEX_FILES.items():
        if not path.exists():
            log.warning(f"{path.name} not found — run fetch scripts to populate it.")
            continue
        df = pd.read_csv(path, dtype=str).fillna("")
        df["index"] = index_name
        frames.append(df)

    if not frames:
        return pd.DataFrame(
            columns=["ticker", "name", "sector", "sub_industry", "indexes", "name_lower"]
        )

    combined = pd.concat(frames, ignore_index=True)
    combined["ticker"] = combined["ticker"].str.upper().str.strip()

    # Merge rows for tickers in multiple indexes — collapse index column into a list
    indexes_by_ticker = (
        combined.groupby("ticker")["index"]
        .apply(lambda x: sorted(x.tolist()))
        .reset_index()
        .rename(columns={"index": "indexes"})
    )
    # Keep first occurrence of each ticker for all other fields
    deduped = combined.drop_duplicates(subset="ticker").drop(columns=["index"])
    universe = deduped.merge(indexes_by_ticker, on="ticker").reset_index(drop=True)
    universe["name_lower"] = universe["name"].str.lower().str.strip()
    return universe


def get_all_tickers() -> set[str]:
    """Returns every ticker in the combined universe (all three indexes + ETFs)."""
    df = _load_universe()
    return set(df["ticker"].tolist()) | set(_EXTRA_ASSETS.keys())


def get_indexes_for_ticker(ticker: str) -> list[str]:
    """
    Returns which indexes a ticker belongs to.
    e.g., "AAPL" → ["Dow Jones", "NASDAQ-100", "S&P 500"]
    """
    ticker = ticker.upper()
    df = _load_universe()
    row = df[df["ticker"] == ticker]
    if row.empty:
        return []
    return row.iloc[0]["indexes"]


def get_company_info(ticker: str) -> dict | None:
    """
    Returns metadata for a ticker: name, sector, sub_industry, indexes, in_universe.
    Covers all three indexes plus common ETFs/bonds.
    Returns None if completely unrecognised.
    """
    ticker = ticker.upper()
    df = _load_universe()
    row = df[df["ticker"] == ticker]

    if not row.empty:
        r = row.iloc[0]
        return {
            "ticker": ticker,
            "name": r["name"],
            "sector": r["sector"],
            "sub_industry": r["sub_industry"],
            "indexes": r["indexes"],
            "in_universe": True,
        }

    if ticker in _EXTRA_ASSETS:
        sector, sub_industry = _EXTRA_ASSETS[ticker]
        return {
            "ticker": ticker,
            "name": ticker,
            "sector": sector,
            "sub_industry": sub_industry,
            "indexes": [],
            "in_universe": False,
        }

    return None


def resolve_name_to_ticker(name: str) -> str | None:
    """
    Resolves a company name (full or partial) to its ticker.
    Examples:
        "Apple"     → "AAPL"
        "Microsoft" → "MSFT"
        "amazon"    → "AMZN"
    Returns None if no confident match found.
    """
    name_lower = name.lower().strip()
    df = _load_universe()
    if df.empty:
        return None

    # 1. Exact match
    exact = df[df["name_lower"] == name_lower]
    if not exact.empty:
        return exact.iloc[0]["ticker"]

    # 2. Partial contains match
    partial = df[df["name_lower"].str.contains(name_lower, regex=False)]
    if len(partial) == 1:
        return partial.iloc[0]["ticker"]
    if len(partial) > 1:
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
    Searches across all three indexes and known ETFs.
    Examples:
        "APPL"   → "AAPL"
        "GOOGEL" → "GOOGL"
        "MICKROSOFT" → "MSFT" (via name resolution)
    """
    ticker = ticker.upper()
    all_tickers = list(get_all_tickers())
    matches = difflib.get_close_matches(ticker, all_tickers, n=1, cutoff=0.7)
    return matches[0] if matches else None


def get_sector(ticker: str) -> str:
    """Returns the GICS sector for a ticker, or 'Unknown'."""
    info = get_company_info(ticker)
    return info["sector"] if info else "Unknown"


def is_in_universe(ticker: str) -> bool:
    """Returns True if the ticker is known (any index or ETF list)."""
    return ticker.upper() in get_all_tickers()


def get_index_summary() -> dict[str, int]:
    """Returns the number of tickers per index."""
    df = _load_universe()
    summary = {}
    for index_name in _INDEX_FILES:
        count = df["indexes"].apply(lambda x: index_name in x).sum()
        summary[index_name] = int(count)
    return summary
