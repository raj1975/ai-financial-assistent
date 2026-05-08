"""
LangGraph-compatible tools for live market data via yfinance.

These tools are decorated with @tool so LangGraph agents can call them
directly. The LLM decides when and which tool to invoke based on the query.

Each tool includes robust error handling and graceful fallbacks so agent
responses degrade cleanly when the API is unavailable.
"""
import logging
import yfinance as yf
from cachetools import TTLCache, cached
from langchain_core.tools import tool
from src.core.config import get_market_config
from src.data.ticker_universe import get_company_info, suggest_ticker_correction

log = logging.getLogger(__name__)

_cfg = get_market_config()
_TTL = _cfg["cache_ttl_minutes"] * 60  # convert to seconds

# Separate caches per tool — keyed by ticker
_quote_cache: TTLCache = TTLCache(maxsize=256, ttl=_TTL)
_info_cache: TTLCache  = TTLCache(maxsize=256, ttl=_TTL)
_history_cache: TTLCache = TTLCache(maxsize=128, ttl=_TTL)
_news_cache: TTLCache  = TTLCache(maxsize=64,  ttl=_TTL)


def _resolve_ticker(ticker: str) -> tuple[str, str | None]:
    """
    Normalises ticker and checks for a close-match correction.
    Returns (normalised_ticker, correction_message_or_None).
    """
    t = ticker.upper().strip()
    correction = suggest_ticker_correction(t)
    msg = None
    if correction and correction != t:
        msg = f"Note: '{t}' is not recognised — did you mean '{correction}'? Using '{correction}'."
        t = correction
    return t, msg


@tool
def get_stock_quote(ticker: str) -> dict:
    """
    Fetches the current price, daily change, volume, and 52-week range
    for any publicly traded stock or ETF.

    Args:
        ticker: Stock ticker symbol (e.g., 'AAPL', 'MSFT', 'VTI').

    Returns:
        Dictionary with keys: ticker, name, price, change, change_pct,
        volume, week_52_high, week_52_low, market_cap, correction_note.
    """
    ticker, correction_note = _resolve_ticker(ticker)

    if ticker in _quote_cache:
        return _quote_cache[ticker]

    try:
        t = yf.Ticker(ticker)
        fi = t.fast_info
        info = t.info

        result = {
            "ticker": ticker,
            "name": info.get("longName") or info.get("shortName", ticker),
            "price": round(fi.last_price, 2) if fi.last_price else None,
            "previous_close": round(fi.previous_close, 2) if fi.previous_close else None,
            "change": round(fi.last_price - fi.previous_close, 2)
                      if fi.last_price and fi.previous_close else None,
            "change_pct": round(
                ((fi.last_price - fi.previous_close) / fi.previous_close) * 100, 2
            ) if fi.last_price and fi.previous_close else None,
            "volume": fi.last_volume,
            "week_52_high": round(fi.year_high, 2) if fi.year_high else None,
            "week_52_low": round(fi.year_low, 2) if fi.year_low else None,
            "market_cap": fi.market_cap,
            "correction_note": correction_note,
        }
        _quote_cache[ticker] = result
        return result

    except Exception as e:
        log.warning(f"get_stock_quote failed for {ticker}: {e}")
        return {
            "ticker": ticker,
            "error": f"Could not fetch quote for {ticker}. Please check the symbol and try again.",
            "correction_note": correction_note,
        }


@tool
def get_stock_fundamentals(ticker: str) -> dict:
    """
    Fetches fundamental data for a stock: PE ratio, EPS, dividend yield,
    beta, sector, industry, and business description.

    Args:
        ticker: Stock ticker symbol (e.g., 'AAPL').

    Returns:
        Dictionary with fundamental metrics and company description.
    """
    ticker, correction_note = _resolve_ticker(ticker)

    if ticker in _info_cache:
        return _info_cache[ticker]

    try:
        info = yf.Ticker(ticker).info

        # Enrich sector/industry from S&P 500 loader if yfinance doesn't have it
        sp500_info = get_company_info(ticker)

        result = {
            "ticker": ticker,
            "name": info.get("longName", ticker),
            "sector": info.get("sector") or (sp500_info["sector"] if sp500_info else "Unknown"),
            "industry": info.get("industry") or (sp500_info["sub_industry"] if sp500_info else "Unknown"),
            "description": (info.get("longBusinessSummary", "")[:500] + "...")
                           if info.get("longBusinessSummary") else "No description available.",
            "pe_ratio": info.get("trailingPE"),
            "forward_pe": info.get("forwardPE"),
            "eps": info.get("trailingEps"),
            "dividend_yield": round(info.get("dividendYield", 0) * 100, 2)
                              if info.get("dividendYield") else None,
            "beta": info.get("beta"),
            "profit_margin": round(info.get("profitMargins", 0) * 100, 2)
                             if info.get("profitMargins") else None,
            "roe": round(info.get("returnOnEquity", 0) * 100, 2)
                   if info.get("returnOnEquity") else None,
            "debt_to_equity": info.get("debtToEquity"),
            "in_sp500": sp500_info.get("in_sp500", False) if sp500_info else False,
            "correction_note": correction_note,
        }
        _info_cache[ticker] = result
        return result

    except Exception as e:
        log.warning(f"get_stock_fundamentals failed for {ticker}: {e}")
        return {
            "ticker": ticker,
            "error": f"Could not fetch fundamentals for {ticker}.",
            "correction_note": correction_note,
        }


@tool
def get_price_history(ticker: str, period: str = "1y") -> dict:
    """
    Fetches historical price data for a stock or ETF.

    Args:
        ticker: Stock ticker symbol.
        period: Time period — valid values: '1mo', '3mo', '6mo', '1y', '2y', '5y'.

    Returns:
        Dictionary with dates and closing prices for charting.
    """
    ticker, correction_note = _resolve_ticker(ticker)
    cache_key = f"{ticker}_{period}"

    if cache_key in _history_cache:
        return _history_cache[cache_key]

    valid_periods = {"1mo", "3mo", "6mo", "1y", "2y", "5y"}
    if period not in valid_periods:
        period = "1y"

    try:
        hist = yf.Ticker(ticker).history(period=period)
        if hist.empty:
            return {"ticker": ticker, "error": f"No historical data found for {ticker}."}

        result = {
            "ticker": ticker,
            "period": period,
            "dates": hist.index.strftime("%Y-%m-%d").tolist(),
            "closes": [round(p, 2) for p in hist["Close"].tolist()],
            "start_price": round(hist["Close"].iloc[0], 2),
            "end_price": round(hist["Close"].iloc[-1], 2),
            "period_return_pct": round(
                ((hist["Close"].iloc[-1] - hist["Close"].iloc[0]) / hist["Close"].iloc[0]) * 100, 2
            ),
            "correction_note": correction_note,
        }
        _history_cache[cache_key] = result
        return result

    except Exception as e:
        log.warning(f"get_price_history failed for {ticker}: {e}")
        return {"ticker": ticker, "error": f"Could not fetch price history for {ticker}."}


@tool
def get_market_news(ticker: str, max_items: int = 5) -> dict:
    """
    Fetches recent news headlines for a stock or ETF.

    Args:
        ticker:    Stock ticker symbol.
        max_items: Maximum number of news items to return (default 5).

    Returns:
        Dictionary with a list of recent news items (title, publisher, link).
    """
    ticker, correction_note = _resolve_ticker(ticker)

    if ticker in _news_cache:
        return _news_cache[ticker]

    try:
        news_raw = yf.Ticker(ticker).news or []
        items = []
        for item in news_raw[:max_items]:
            content = item.get("content", {})
            items.append({
                "title": content.get("title", "No title"),
                "publisher": content.get("provider", {}).get("displayName", "Unknown"),
                "link": content.get("canonicalUrl", {}).get("url", ""),
                "published": content.get("pubDate", ""),
            })

        result = {
            "ticker": ticker,
            "news": items,
            "correction_note": correction_note,
        }
        _news_cache[ticker] = result
        return result

    except Exception as e:
        log.warning(f"get_market_news failed for {ticker}: {e}")
        return {"ticker": ticker, "news": [], "error": f"Could not fetch news for {ticker}."}


@tool
def get_multiple_quotes(tickers: list[str]) -> list[dict]:
    """
    Fetches current quotes for a list of tickers in one call.
    Useful for portfolio-level price lookups.

    Args:
        tickers: List of ticker symbols.

    Returns:
        List of quote dictionaries (same structure as get_stock_quote).
    """
    return [get_stock_quote.invoke({"ticker": t}) for t in tickers]


# Expose all tools as a list for easy registration in LangGraph agents
MARKET_TOOLS = [
    get_stock_quote,
    get_stock_fundamentals,
    get_price_history,
    get_market_news,
    get_multiple_quotes,
]
