"""
LangGraph-compatible tool for live foreign exchange (forex) rates via yfinance.

Supports any currency pair yfinance recognises (e.g. USDINR=X, EURUSD=X).
Includes a name→code resolver so users can say "dollar to rupee" naturally.
"""
import logging
from langchain_core.tools import tool
from cachetools import TTLCache, cached

log = logging.getLogger(__name__)

# 30-minute cache — forex rates change constantly but this is educational
_forex_cache: TTLCache = TTLCache(maxsize=128, ttl=1800)

# Common currency names → ISO 4217 codes
_CURRENCY_NAMES: dict[str, str] = {
    # Major currencies
    "dollar": "USD", "usd": "USD", "us dollar": "USD", "american dollar": "USD",
    "euro": "EUR", "eur": "EUR",
    "pound": "GBP", "gbp": "GBP", "british pound": "GBP", "sterling": "GBP",
    "yen": "JPY", "jpy": "JPY", "japanese yen": "JPY",
    "franc": "CHF", "chf": "CHF", "swiss franc": "CHF",
    "cad": "CAD", "canadian dollar": "CAD",
    "aud": "AUD", "australian dollar": "AUD",
    "nzd": "NZD", "new zealand dollar": "NZD",
    # Asian currencies
    "rupee": "INR", "inr": "INR", "indian rupee": "INR",
    "rupiah": "IDR", "idr": "IDR", "indonesian rupiah": "IDR",
    "won": "KRW", "krw": "KRW", "korean won": "KRW",
    "yuan": "CNY", "cny": "CNY", "renminbi": "CNY", "rmb": "CNY",
    "chinese yuan": "CNY",
    "baht": "THB", "thb": "THB", "thai baht": "THB",
    "ringgit": "MYR", "myr": "MYR", "malaysian ringgit": "MYR",
    "peso": "MXN", "mxn": "MXN",   # defaults to Mexican peso
    "philippine peso": "PHP", "php": "PHP",
    "singapore dollar": "SGD", "sgd": "SGD",
    "hong kong dollar": "HKD", "hkd": "HKD",
    # Middle East / Africa
    "dirham": "AED", "aed": "AED", "uae dirham": "AED",
    "riyal": "SAR", "sar": "SAR", "saudi riyal": "SAR",
    "shekel": "ILS", "ils": "ILS", "israeli shekel": "ILS",
    "rand": "ZAR", "zar": "ZAR", "south african rand": "ZAR",
    # Latin America
    "real": "BRL", "brl": "BRL", "brazilian real": "BRL",
    "colombian peso": "COP", "cop": "COP",
    "chilean peso": "CLP", "clp": "CLP",
    # Eastern Europe
    "ruble": "RUB", "rub": "RUB", "russian ruble": "RUB",
    "zloty": "PLN", "pln": "PLN", "polish zloty": "PLN",
    "koruna": "CZK", "czk": "CZK",
    "forint": "HUF", "huf": "HUF",
    # Crypto (yfinance supports these too)
    "bitcoin": "BTC", "btc": "BTC",
    "ethereum": "ETH", "eth": "ETH",
}


def resolve_currency(name: str) -> str | None:
    """
    Resolves a currency name or code to its ISO 4217 code.
    Returns None if unrecognised.
    """
    cleaned = name.strip().lower()
    # Direct ISO code match (3-letter uppercase)
    if cleaned.upper() in {v for v in _CURRENCY_NAMES.values()}:
        return cleaned.upper()
    return _CURRENCY_NAMES.get(cleaned)


def _build_pair_symbol(from_code: str, to_code: str) -> str:
    """Returns the yfinance ticker symbol for a currency pair."""
    if to_code == "USD":
        # yfinance prefers e.g. EURUSD=X not USDEUR=X for USD as quote
        return f"{from_code}USD=X"
    return f"{from_code}{to_code}=X"


@tool
def get_forex_rate(from_currency: str, to_currency: str) -> dict:
    """
    Returns the live exchange rate between two currencies.

    Args:
        from_currency: Source currency name or ISO code (e.g. 'dollar', 'USD', 'euro').
        to_currency:   Target currency name or ISO code (e.g. 'rupee', 'INR', 'yen').

    Returns:
        Dict with rate, pair, from_code, to_code, and a formatted label.
        Returns an error dict if the pair cannot be fetched.
    """
    from_code = resolve_currency(from_currency)
    to_code   = resolve_currency(to_currency)

    if not from_code:
        return {"error": f"Unrecognised currency: '{from_currency}'. Try using the ISO code (e.g. USD, EUR, INR)."}
    if not to_code:
        return {"error": f"Unrecognised currency: '{to_currency}'. Try using the ISO code (e.g. USD, EUR, INR)."}

    cache_key = f"{from_code}{to_code}"
    if cache_key in _forex_cache:
        return _forex_cache[cache_key]

    try:
        import yfinance as yf
        symbol = _build_pair_symbol(from_code, to_code)
        ticker = yf.Ticker(symbol)
        info   = ticker.fast_info

        rate = getattr(info, "last_price", None)
        if rate is None:
            # Fallback: pull 1-day history
            hist = ticker.history(period="1d")
            if not hist.empty:
                rate = float(hist["Close"].iloc[-1])

        if rate is None:
            return {"error": f"Could not fetch rate for {from_code}/{to_code}. The pair may not be supported."}

        result = {
            "from_code":    from_code,
            "to_code":      to_code,
            "pair":         f"{from_code}/{to_code}",
            "symbol":       symbol,
            "rate":         round(rate, 6),
            "label":        f"1 {from_code} = {rate:,.4f} {to_code}",
            "note":         "Live rate via Yahoo Finance. Rates are indicative and may differ from bank/interbank rates.",
        }
        _forex_cache[cache_key] = result
        log.info("Forex %s/%s → %s", from_code, to_code, rate)
        return result

    except Exception as exc:
        log.warning("Forex fetch failed for %s/%s: %s", from_code, to_code, exc)
        return {"error": f"Failed to fetch {from_code}/{to_code} rate: {exc}"}


# Convenience list for LangGraph tool binding
FOREX_TOOLS = [get_forex_rate]
