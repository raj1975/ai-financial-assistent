"""
Downloads the current S&P 500 constituent list from Wikipedia and saves it
as src/data/sp500_tickers.csv.

Usage:
    python -m src.data.fetch_sp500

Requires: pandas, requests, lxml (already in requirements.txt)
"""
import logging
import pandas as pd
from pathlib import Path

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

OUTPUT_PATH = Path(__file__).parent / "sp500_tickers.csv"
WIKIPEDIA_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def fetch_and_save() -> pd.DataFrame:
    log.info("Fetching S&P 500 list from Wikipedia...")
    tables = pd.read_html(WIKIPEDIA_URL)
    df = tables[0]  # First table on the page is the constituent list

    df = df.rename(columns={
        "Symbol": "ticker",
        "Security": "name",
        "GICS Sector": "sector",
        "GICS Sub-Industry": "sub_industry",
        "Headquarters Location": "headquarters",
    })

    df["ticker"] = df["ticker"].str.replace(".", "-", regex=False)  # BRK.B → BRK-B
    df = df[["ticker", "name", "sector", "sub_industry"]].drop_duplicates(subset="ticker")
    df = df.sort_values("ticker").reset_index(drop=True)

    df.to_csv(OUTPUT_PATH, index=False)
    log.info(f"Saved {len(df)} tickers to {OUTPUT_PATH}")
    return df


if __name__ == "__main__":
    fetch_and_save()
