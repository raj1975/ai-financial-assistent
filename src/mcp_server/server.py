"""
Finance MCP Server — exposes live market data and currency conversion tools
via the Model Context Protocol (stdio transport).

Tools exposed:
  - get_live_price(ticker)                        → latest price + daily change
  - get_stock_quote_extended(ticker)              → full quote with 52-week range, PE, beta
  - get_exchange_rate(from_currency, to_currency) → live forex rate
  - convert_currency(amount, from_currency, to_currency) → converted amount

Run standalone:
    python src/mcp_server/server.py

Agents connect to this server via src/mcp_server/client.py (stdio transport).
"""
import logging
import sys
from pathlib import Path

# Ensure project root is importable when run as a subprocess
sys.path.insert(0, str(Path(__file__).parents[2]))

from mcp.server.fastmcp import FastMCP
import yfinance as yf
from cachetools import TTLCache

log = logging.getLogger(__name__)

mcp = FastMCP(
    "finance-assistant",
    instructions=(
        "Provides live stock prices, extended quote data, and currency conversion "
        "for the AI Finance Assistant. All data sourced from Yahoo Finance."
    ),
)

# Short-lived caches — prices change frequently
_price_cache: TTLCache = TTLCache(maxsize=256, ttl=60)    # 1-min for live prices
_forex_cache: TTLCache = TTLCache(maxsize=128, ttl=300)   # 5-min for forex rates


# ---------------------------------------------------------------------------
# Currency name resolver (shared by rate + conversion tools)
# ---------------------------------------------------------------------------

_CURRENCY_MAP: dict[str, str] = {
    "dollar": "USD", "usd": "USD", "us dollar": "USD", "american dollar": "USD",
    "euro": "EUR", "eur": "EUR",
    "pound": "GBP", "gbp": "GBP", "sterling": "GBP", "british pound": "GBP",
    "yen": "JPY", "jpy": "JPY", "japanese yen": "JPY",
    "franc": "CHF", "chf": "CHF", "swiss franc": "CHF",
    "rupee": "INR", "inr": "INR", "indian rupee": "INR",
    "yuan": "CNY", "cny": "CNY", "renminbi": "CNY", "rmb": "CNY",
    "won": "KRW", "krw": "KRW", "korean won": "KRW",
    "cad": "CAD", "canadian dollar": "CAD",
    "aud": "AUD", "australian dollar": "AUD",
    "nzd": "NZD", "new zealand dollar": "NZD",
    "sgd": "SGD", "singapore dollar": "SGD",
    "hkd": "HKD", "hong kong dollar": "HKD",
    "rand": "ZAR", "zar": "ZAR", "south african rand": "ZAR",
    "real": "BRL", "brl": "BRL", "brazilian real": "BRL",
    "peso": "MXN", "mxn": "MXN",
    "ruble": "RUB", "rub": "RUB",
    "dirham": "AED", "aed": "AED", "uae dirham": "AED",
    "riyal": "SAR", "sar": "SAR", "saudi riyal": "SAR",
    "rupiah": "IDR", "idr": "IDR",
    "baht": "THB", "thb": "THB",
    "ringgit": "MYR", "myr": "MYR",
    "shekel": "ILS", "ils": "ILS",
    "zloty": "PLN", "pln": "PLN",
    "bitcoin": "BTC", "btc": "BTC",
    "ethereum": "ETH", "eth": "ETH",
}


def _resolve_currency(name: str) -> str | None:
    """Resolves a currency name or ISO code to its 3-letter ISO code."""
    cleaned = name.strip().lower()
    upper = cleaned.upper()
    # Direct ISO code match
    if upper in set(_CURRENCY_MAP.values()):
        return upper
    return _CURRENCY_MAP.get(cleaned)


# ---------------------------------------------------------------------------
# Tool 1: get_live_price — fast, real-time focused
# ---------------------------------------------------------------------------

@mcp.tool()
def get_live_price(ticker: str) -> dict:
    """
    Get the latest traded price and daily change for a stock or ETF.

    Args:
        ticker: Stock ticker symbol (e.g. 'AAPL', 'MSFT', 'SPY', '^GSPC').

    Returns:
        Dict with: ticker, name, price, prev_close, change, change_pct,
        volume, currency. On failure returns an 'error' key.
    """
    t = ticker.upper().strip()
    if t in _price_cache:
        return _price_cache[t]

    try:
        yft  = yf.Ticker(t)
        fi   = yft.fast_info
        info = yft.info

        price = round(fi.last_price, 2) if fi.last_price else None
        prev  = round(fi.previous_close, 2) if fi.previous_close else None
        change     = round(price - prev, 2) if (price and prev) else None
        change_pct = round((change / prev) * 100, 2) if (change and prev) else None

        result = {
            "ticker":     t,
            "name":       info.get("longName") or info.get("shortName", t),
            "price":      price,
            "prev_close": prev,
            "change":     change,
            "change_pct": change_pct,
            "volume":     fi.last_volume,
            "currency":   info.get("currency", "USD"),
        }
        _price_cache[t] = result
        log.debug("get_live_price(%s) → %s", t, price)
        return result

    except Exception as exc:
        log.warning("get_live_price(%s) failed: %s", t, exc)
        return {"ticker": t, "error": f"Could not fetch price for {t}: {exc}"}


# ---------------------------------------------------------------------------
# Tool 2: get_stock_quote_extended — full fundamentals + 52-week range
# ---------------------------------------------------------------------------

@mcp.tool()
def get_stock_quote_extended(ticker: str) -> dict:
    """
    Get an extended stock quote including 52-week range, market cap,
    PE ratio, beta, dividend yield, and sector.

    Args:
        ticker: Stock ticker symbol (e.g. 'AAPL', 'TSLA').

    Returns:
        Dict with: ticker, name, price, change_pct, week_52_high,
        week_52_low, market_cap, volume, pe_ratio, beta, dividend_yield,
        sector. On failure returns an 'error' key.
    """
    t = ticker.upper().strip()
    cache_key = f"ext_{t}"
    if cache_key in _price_cache:
        return _price_cache[cache_key]

    try:
        yft  = yf.Ticker(t)
        fi   = yft.fast_info
        info = yft.info

        price = round(fi.last_price, 2) if fi.last_price else None
        prev  = round(fi.previous_close, 2) if fi.previous_close else None
        change_pct = (
            round(((price - prev) / prev) * 100, 2)
            if (price and prev) else None
        )

        result = {
            "ticker":         t,
            "name":           info.get("longName") or info.get("shortName", t),
            "price":          price,
            "prev_close":     prev,
            "change_pct":     change_pct,
            "week_52_high":   round(fi.year_high, 2) if fi.year_high else None,
            "week_52_low":    round(fi.year_low, 2) if fi.year_low else None,
            "market_cap":     fi.market_cap,
            "volume":         fi.last_volume,
            "pe_ratio":       info.get("trailingPE"),
            "beta":           info.get("beta"),
            "dividend_yield": (
                round(info.get("dividendYield", 0) * 100, 2)
                if info.get("dividendYield") else None
            ),
            "sector":         info.get("sector", "Unknown"),
            "currency":       info.get("currency", "USD"),
        }
        _price_cache[cache_key] = result
        return result

    except Exception as exc:
        log.warning("get_stock_quote_extended(%s) failed: %s", t, exc)
        return {"ticker": t, "error": f"Could not fetch extended quote for {t}: {exc}"}


# ---------------------------------------------------------------------------
# Tool 3: get_exchange_rate — live forex rate between two currencies
# ---------------------------------------------------------------------------

@mcp.tool()
def get_exchange_rate(from_currency: str, to_currency: str) -> dict:
    """
    Get the live exchange rate between two currencies.

    Args:
        from_currency: Source currency — ISO code or name (e.g. 'USD', 'dollar', 'euro').
        to_currency:   Target currency — ISO code or name (e.g. 'INR', 'rupee', 'GBP').

    Returns:
        Dict with: from_code, to_code, pair, rate, label, note.
        On failure returns an 'error' key.
    """
    from_code = _resolve_currency(from_currency)
    to_code   = _resolve_currency(to_currency)

    if not from_code:
        return {"error": f"Unrecognised currency: '{from_currency}'. Use an ISO code like USD, EUR, INR."}
    if not to_code:
        return {"error": f"Unrecognised currency: '{to_currency}'. Use an ISO code like USD, EUR, INR."}
    if from_code == to_code:
        return {
            "from_code": from_code, "to_code": to_code,
            "pair": f"{from_code}/{to_code}", "rate": 1.0,
            "label": f"1 {from_code} = 1.0000 {to_code}",
            "note": "Same currency — no conversion needed.",
        }

    cache_key = f"{from_code}{to_code}"
    if cache_key in _forex_cache:
        return _forex_cache[cache_key]

    try:
        # yfinance convention: EURUSD=X, GBPINR=X, etc.
        symbol = f"{from_code}{to_code}=X"
        yft    = yf.Ticker(symbol)
        fi     = yft.fast_info
        rate   = getattr(fi, "last_price", None)

        if rate is None:
            # Fallback: pull 1-day history
            hist = yft.history(period="1d")
            if not hist.empty:
                rate = float(hist["Close"].iloc[-1])

        if rate is None:
            return {"error": f"Could not fetch rate for {from_code}/{to_code}. Pair may not be supported."}

        rate = round(rate, 6)
        result = {
            "from_code": from_code,
            "to_code":   to_code,
            "pair":      f"{from_code}/{to_code}",
            "rate":      rate,
            "label":     f"1 {from_code} = {rate:,.4f} {to_code}",
            "note":      "Live rate via Yahoo Finance. Indicative — may differ from interbank/bank rates.",
        }
        _forex_cache[cache_key] = result
        log.debug("get_exchange_rate(%s/%s) → %s", from_code, to_code, rate)
        return result

    except Exception as exc:
        log.warning("get_exchange_rate(%s/%s) failed: %s", from_code, to_code, exc)
        return {"error": f"Failed to fetch {from_code}/{to_code} rate: {exc}"}


# ---------------------------------------------------------------------------
# Tool 4: convert_currency — amount conversion with live rate
# ---------------------------------------------------------------------------

@mcp.tool()
def convert_currency(amount: float, from_currency: str, to_currency: str) -> dict:
    """
    Convert an amount from one currency to another using live forex rates.

    Args:
        amount:        The numeric amount to convert (e.g. 100.0, 1500.0).
        from_currency: Source currency — ISO code or name (e.g. 'USD', 'dollar').
        to_currency:   Target currency — ISO code or name (e.g. 'INR', 'rupee').

    Returns:
        Dict with: from_code, to_code, pair, rate, amount, converted_amount,
        label, note. On failure returns an 'error' key.
    """
    rate_result = get_exchange_rate(from_currency, to_currency)
    if "error" in rate_result:
        return rate_result

    rate      = rate_result["rate"]
    converted = round(amount * rate, 4)

    return {
        **rate_result,
        "amount":           amount,
        "converted_amount": converted,
        "label": (
            f"{amount:,.2f} {rate_result['from_code']} "
            f"= {converted:,.4f} {rate_result['to_code']}"
        ),
    }


# ---------------------------------------------------------------------------
# Entry point — run as stdio MCP server
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    mcp.run()   # default transport is stdio
