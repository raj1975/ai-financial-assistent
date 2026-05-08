"""
News aggregation utility.

Fetches financial news from Yahoo Finance via yfinance across:
- Major market indexes (S&P 500, Dow Jones, NASDAQ-100)
- Key sector ETFs
- User portfolio tickers (when provided)

Deduplicates, ranks by recency, and returns a clean list.
"""
import re
import logging
from datetime import datetime, timezone
from cachetools import TTLCache
from src.core.config import get_market_config
from src.data.ticker_universe import is_in_universe

log = logging.getLogger(__name__)

_cfg = get_market_config()
_TTL = _cfg["cache_ttl_minutes"] * 60

_news_cache: TTLCache = TTLCache(maxsize=32, ttl=_TTL)

# Sources for general market news
_MARKET_NEWS_TICKERS = [
    "^GSPC",   # S&P 500
    "^DJI",    # Dow Jones
    "^NDX",    # NASDAQ-100
    "BRK-B",   # Berkshire — broad market bellwether
]

# One ETF per GICS sector for sector-level news
_SECTOR_ETF_MAP = {
    "Information Technology": "XLK",
    "Health Care":            "XLV",
    "Financials":             "XLF",
    "Consumer Discretionary": "XLY",
    "Communication Services": "XLC",
    "Industrials":            "XLI",
    "Consumer Staples":       "XLP",
    "Energy":                 "XLE",
    "Utilities":              "XLU",
    "Real Estate":            "XLRE",
    "Materials":              "XLB",
}

# Simple topic keyword map for tagging
_TOPIC_KEYWORDS = {
    "Earnings":   ["earnings", "revenue", "profit", "eps", "beat", "miss", "guidance", "quarterly"],
    "Fed/Rates":  ["federal reserve", "fed", "interest rate", "fomc", "powell", "rate hike", "rate cut", "inflation"],
    "M&A":        ["merger", "acquisition", "buyout", "takeover", "deal", "acquired"],
    "IPO":        ["ipo", "initial public offering", "debut", "listing", "went public"],
    "Macro":      ["gdp", "unemployment", "jobs", "recession", "economy", "cpi", "ppi"],
    "Sector":     ["sector", "industry", "energy", "technology", "healthcare", "financials"],
    "Crypto":     ["bitcoin", "ethereum", "crypto", "blockchain", "digital asset"],
    "Dividends":  ["dividend", "yield", "payout", "distribution"],
}


def _parse_pub_date(pub_date_str: str) -> datetime:
    """Parses ISO 8601 date string, returns UTC datetime."""
    try:
        return datetime.fromisoformat(pub_date_str.replace("Z", "+00:00"))
    except Exception:
        return datetime.now(timezone.utc)


def _tag_topics(title: str, description: str = "") -> list[str]:
    """Returns matching topic tags for a headline."""
    text = (title + " " + description).lower()
    return [
        topic for topic, keywords in _TOPIC_KEYWORDS.items()
        if any(kw in text for kw in keywords)
    ] or ["General"]


def _extract_tickers_from_text(text: str) -> list[str]:
    """Extracts uppercase ticker-like tokens from a text string."""
    candidates = re.findall(r"\b([A-Z]{2,5})\b", text)
    skip = {"I", "A", "US", "UK", "EU", "CEO", "CFO", "IPO", "ETF",
            "GDP", "CPI", "PPI", "FED", "SEC", "IRS", "EPS", "YOY"}
    return [c for c in candidates if c not in skip and is_in_universe(c)]


def fetch_news_for_tickers(tickers: list[str], max_per_ticker: int = 5) -> list[dict]:
    """Fetches and deduplicates news for a list of tickers."""
    import yfinance as yf

    seen_titles: set[str] = set()
    articles = []

    for ticker in tickers:
        cache_key = f"news_{ticker}"
        if cache_key in _news_cache:
            raw = _news_cache[cache_key]
        else:
            try:
                raw = yf.Ticker(ticker).news or []
                _news_cache[cache_key] = raw
            except Exception as e:
                log.warning(f"Failed to fetch news for {ticker}: {e}")
                continue

        for item in raw[:max_per_ticker]:
            content = item.get("content", {})
            title = content.get("title", "").strip()
            if not title or title in seen_titles:
                continue
            seen_titles.add(title)

            pub_date_str = content.get("pubDate", "")
            pub_dt = _parse_pub_date(pub_date_str)
            summary = content.get("summary", "")

            articles.append({
                "title":       title,
                "publisher":   content.get("provider", {}).get("displayName", "Unknown"),
                "link":        content.get("canonicalUrl", {}).get("url", ""),
                "published":   pub_dt.strftime("%Y-%m-%d %H:%M UTC"),
                "pub_dt":      pub_dt,
                "summary":     summary[:300] if summary else "",
                "topics":      _tag_topics(title, summary),
                "tickers":     _extract_tickers_from_text(title + " " + summary),
                "source_ticker": ticker,
                "sentiment":   None,   # filled in by LLM later
                "impact_score": None,  # filled in by LLM later
            })

    # Sort by recency
    articles.sort(key=lambda x: x["pub_dt"], reverse=True)
    return articles


def fetch_market_news(max_total: int = 10) -> list[dict]:
    """Fetches general market news from index tickers."""
    return fetch_news_for_tickers(_MARKET_NEWS_TICKERS, max_per_ticker=5)[:max_total]


def fetch_sector_news(sector: str, max_total: int = 5) -> list[dict]:
    """Fetches news for a specific GICS sector via its ETF."""
    etf = _SECTOR_ETF_MAP.get(sector)
    if not etf:
        log.warning(f"No ETF mapped for sector: {sector}")
        return []
    return fetch_news_for_tickers([etf], max_per_ticker=max_total)


def fetch_portfolio_news(portfolio_tickers: list[str], max_total: int = 10) -> list[dict]:
    """Fetches news prioritised for a user's portfolio holdings."""
    return fetch_news_for_tickers(portfolio_tickers, max_per_ticker=3)[:max_total]


def aggregate_news(
    portfolio_tickers: list[str] | None = None,
    sector_filter: str | None = None,
    max_total: int = 10,
) -> list[dict]:
    """
    Aggregates news from all sources, deduplicates, and returns top N.
    Portfolio tickers appear first if provided.
    """
    articles = []
    seen = set()

    def _add(new_articles: list[dict]):
        for a in new_articles:
            if a["title"] not in seen:
                seen.add(a["title"])
                articles.append(a)

    if portfolio_tickers:
        _add(fetch_portfolio_news(portfolio_tickers, max_total=max_total))

    if sector_filter:
        _add(fetch_sector_news(sector_filter, max_total=5))

    _add(fetch_market_news(max_total=max_total))

    return articles[:max_total]


def get_trending_tickers(articles: list[dict]) -> list[tuple[str, int]]:
    """
    Returns tickers sorted by mention frequency across all articles.
    Returns list of (ticker, count) tuples.
    """
    from collections import Counter
    counter = Counter()
    for article in articles:
        for ticker in article.get("tickers", []):
            counter[ticker] += 1
    return counter.most_common(10)
