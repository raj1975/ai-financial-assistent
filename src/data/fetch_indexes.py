"""
Downloads current constituent lists for S&P 500, Dow Jones 30, and NASDAQ-100
from Wikipedia and saves them as CSV files in src/data/.

Usage:
    python -m src.data.fetch_indexes

Requires: pandas, lxml (already in requirements.txt)
"""
import io
import logging
import requests
import pandas as pd
from pathlib import Path

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

_DATA_DIR = Path(__file__).parent

_SOURCES = [
    {
        "name": "S&P 500",
        "url": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
        "table_index": 0,
        "column_map": {
            "Symbol": "ticker",
            "Security": "name",
            "GICS Sector": "sector",
            "GICS Sub-Industry": "sub_industry",
        },
        "output": _DATA_DIR / "sp500_tickers.csv",
    },
    {
        "name": "Dow Jones 30",
        "url": "https://en.wikipedia.org/wiki/Dow_Jones_Industrial_Average",
        "table_index": 1,
        "column_map": {
            "Symbol": "ticker",
            "Company": "name",
            "Sector": "sector",
        },
        "output": _DATA_DIR / "dow30_tickers.csv",
    },
    {
        "name": "NASDAQ-100",
        "url": "https://en.wikipedia.org/wiki/Nasdaq-100",
        "table_index": 5,
        "column_map": {
            "Ticker": "ticker",
            "Company": "name",
            "ICB Industry[14]": "sector",
            "ICB Subsector[14]": "sub_industry",
        },
        "output": _DATA_DIR / "nasdaq100_tickers.csv",
    },
]


def fetch_index(source: dict) -> pd.DataFrame | None:
    """
    Fetch a single index constituent table from Wikipedia and save it as a CSV.
    Returns the cleaned DataFrame on success, or None if the fetch fails.
    """

    log.info(f"Fetching {source['name']} from Wikipedia...")
    try:
        resp = requests.get(source["url"], timeout=15,
                            headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        tables = pd.read_html(io.StringIO(resp.text))
        df = tables[source["table_index"]]
        df = df.rename(columns=source["column_map"])

        # Keep only mapped columns that exist
        keep = [v for v in source["column_map"].values() if v in df.columns]
        df = df[keep].copy()

        # Add missing columns with empty string
        for col in ["ticker", "name", "sector", "sub_industry"]:
            if col not in df.columns:
                df[col] = ""

        df["ticker"] = df["ticker"].astype(str).str.replace(".", "-", regex=False).str.upper().str.strip()
        df = df.drop_duplicates(subset="ticker").sort_values("ticker").reset_index(drop=True)
        df.to_csv(source["output"], index=False)
        log.info(f"  Saved {len(df)} tickers → {source['output'].name}")
        return df

    except Exception as e:
        log.error(f"  Failed to fetch {source['name']}: {e}")
        log.info(f"  Pre-seeded CSV at {source['output'].name} will be used as fallback.")
        return None


def fetch_all():
    """
    Iterate over all configured index sources and fetch each one in order.
    Logs a reminder to rebuild the FAISS index after all CSVs are refreshed.
    """
    for source in _SOURCES:
        fetch_index(source)
    log.info("\nAll indexes updated. Run `python -m src.rag.build_index` to rebuild the RAG index.")


if __name__ == "__main__":
    fetch_all()
