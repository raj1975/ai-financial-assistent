import re
import logging
from src.core.base_agent import BaseAgent
from src.rag.retriever import retrieve, format_context
from src.utils.market_tools import (
    get_stock_quote,
    get_stock_fundamentals,
    get_price_history,
    get_market_news,
    MARKET_TOOLS,
)
from src.utils.forex_tools import get_forex_rate, resolve_currency
from src.data.ticker_universe import (
    resolve_name_to_ticker,
    suggest_ticker_correction,
    get_indexes_for_ticker,
    is_in_universe,
)
from src.mcp_server.client import (
    mcp_get_stock_quote_extended,
    mcp_get_exchange_rate,
)

log = logging.getLogger(__name__)

# All currency names and codes recognised by the forex tool
_CURRENCY_TERMS = (
    r"(?:us\s+)?dollar|euro|pound|sterling|yen|rupee|franc|yuan|renminbi|rmb|"
    r"peso|real|won|dirham|riyal|rand|ruble|zloty|baht|ringgit|rupiah|"
    r"bitcoin|ethereum|"
    r"usd|eur|gbp|jpy|inr|cad|aud|nzd|chf|cny|krw|sgd|hkd|aed|sar|"
    r"brl|mxn|php|thb|myr|idr|ils|zar|rub|pln|czk|huf|cop|clp|btc|eth"
)

# Forex pattern: matches "dollar rupee", "dollar to rupee", "USD INR", "USD/INR", etc.
_FOREX_PATTERN = re.compile(
    rf"({_CURRENCY_TERMS})"                                          # from-currency
    rf"(?:\s*(?:to|in|vs\.?|versus|per|into|/)\s*|\s+)"            # optional connector or just a space
    rf"({_CURRENCY_TERMS})"                                          # to-currency
    rf"(?:\s+(?:exchange\s+rate|rate|conversion|price|value|today))?",
    re.IGNORECASE,
)

SYSTEM_PROMPT = """You are a market analysis educator helping users understand stock market \
trends, individual securities, broader market conditions, and foreign exchange rates.

Your capabilities:
- Explain current price movements and what they mean
- Provide context around 52-week highs/lows and historical performance
- Describe fundamental metrics (PE ratio, beta, dividend yield) in plain English
- Summarise recent news and explain its potential market impact
- Explain how macroeconomic factors (interest rates, inflation, GDP) affect markets
- Compare a stock's performance to its index benchmarks (S&P 500, Dow Jones, NASDAQ-100)

Guidelines:
- Always ground analysis in the data returned by tools — never fabricate prices or metrics
- Explain financial metrics before using them (e.g., define PE ratio when first mentioned)
- Note which index(es) a stock belongs to when relevant
- Provide balanced perspectives — avoid hype or doom framing
- Distinguish clearly between what the data shows vs. what it might imply
- Never predict future stock prices or recommend buying/selling specific securities
- If a ticker is not recognised, say so and suggest checking the symbol
"""

# Market-wide benchmark tickers for contextual comparison
_BENCHMARKS = {
    "S&P 500":    "^GSPC",
    "Dow Jones":  "^DJI",
    "NASDAQ-100": "^NDX",
    "VIX":        "^VIX",
}


class MarketAnalysisAgent(BaseAgent):
    """
    Provides real-time market insights by combining live yfinance data with
    RAG-retrieved educational context. Handles both individual stock analysis
    and broad market condition queries.
    """

    name = "market_analysis"
    description = (
        "Provides real-time market insights: stock quotes, fundamentals, price history, "
        "recent news, and market trend analysis. Handles queries about individual stocks, "
        "sector performance, and broader market conditions (bull/bear markets, volatility, "
        "economic indicators)."
    )

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT

    def process(
        self, query: str, context: str = "", history: list = None
    ) -> "str | tuple[str, dict]":
        """
        Returns a plain string for broad-market / forex-only queries,
        or a (text, metadata) tuple when a specific ticker is found.
        The metadata dict carries chart data for render_market_panel():
          - ticker        : primary ticker string
          - price_history : list[{date, close}] for the price chart
          - fundamentals  : {market_cap, pe_ratio, 52w_high, 52w_low}
        """
        # Check for forex query first (via MCP, fallback to direct tool)
        forex_data = self._fetch_forex_if_needed(query)

        tickers = self._extract_tickers(query)
        market_data: dict = {}
        chart_metadata: dict = {}

        if tickers:
            for ticker in tickers:
                market_data[ticker] = self._fetch_full_profile(ticker)
            # Build chart metadata for the primary ticker
            primary = tickers[0]
            chart_metadata = self._build_chart_metadata(primary, market_data.get(primary, {}))
        elif not forex_data:
            # No ticker, no forex — fetch broad market overview
            market_data["market_overview"] = self._fetch_market_overview()

        # RAG context for educational commentary
        if not context:
            chunks = retrieve(query, category="market")
            context = format_context(chunks)

        blocks = []
        if forex_data:
            blocks.append(self._format_forex_data(forex_data))
        if market_data:
            blocks.append(self._format_market_data(market_data))

        data_block = "\n\n".join(blocks)
        augmented_query = (
            f"Live market data:\n{data_block}\n\n"
            f"User question: {query}"
        )

        response = self._safe_invoke(augmented_query, context, history)
        text = self.add_disclaimer(response)

        # Return tuple with chart metadata only when we have ticker-specific data
        if chart_metadata:
            return text, chart_metadata
        return text

    # ------------------------------------------------------------------
    # Forex helpers
    # ------------------------------------------------------------------

    def _fetch_forex_if_needed(self, query: str) -> dict | None:
        """
        Detects currency conversion intent and fetches the live rate.
        Tries MCP first; falls back to direct yfinance tool on failure.
        Returns forex result dict or None if not a forex query.
        """
        m = _FOREX_PATTERN.search(query)
        if not m:
            return None

        from_raw = m.group(1).strip()
        to_raw   = m.group(2).strip()

        from_code = resolve_currency(from_raw)
        to_code   = resolve_currency(to_raw)

        if not from_code or not to_code or from_code == to_code:
            return None

        log.info("Forex intent detected: %s → %s (via MCP)", from_code, to_code)

        # Prefer MCP — falls back to direct tool if MCP unavailable
        result = mcp_get_exchange_rate(from_code, to_code)
        if not result or "error" in result:
            result = get_forex_rate.invoke({"from_currency": from_code, "to_currency": to_code})

        return result if result and "error" not in result else None

    def _format_forex_data(self, forex: dict) -> str:
        """Formats a forex result into a readable block for the LLM prompt."""
        return (
            f"=== Forex Rate: {forex['pair']} ===\n"
            f"  {forex['label']}\n"
            f"  Note: {forex['note']}"
        )

    # ------------------------------------------------------------------
    # Data fetching helpers
    # ------------------------------------------------------------------

    def _fetch_full_profile(self, ticker: str) -> dict:
        """
        Fetches quote, fundamentals, recent history, and news for one ticker.
        Quote is fetched via MCP (get_stock_quote_extended); other data via
        direct yfinance tools (fundamentals, history, news are not in MCP scope).
        Falls back to the direct get_stock_quote tool if MCP is unavailable.
        """
        profile = {}

        # --- Quote via MCP (preferred) ---
        quote = mcp_get_stock_quote_extended(ticker)
        if not quote or "error" in quote:
            # MCP unavailable — fall back to direct LangChain tool
            log.debug("MCP quote unavailable for %s — using direct tool", ticker)
            quote = get_stock_quote.invoke({"ticker": ticker})
        profile["quote"] = quote

        if "error" not in quote:
            profile["fundamentals"] = get_stock_fundamentals.invoke({"ticker": ticker})
            profile["history_3m"]   = get_price_history.invoke(
                {"ticker": ticker, "period": "3mo"}
            )
            profile["news"]    = get_market_news.invoke({"ticker": ticker, "max_items": 3})
            profile["indexes"] = get_indexes_for_ticker(ticker)

        return profile

    def _build_chart_metadata(self, ticker: str, profile: dict) -> dict:
        """
        Extracts chart-ready metadata from a full ticker profile.
        Returns a dict suitable for render_market_panel() in components.py.
        """
        meta: dict = {"ticker": ticker}

        # Price history for the line chart
        hist = profile.get("history_3m", {})
        if hist and "error" not in hist and "dates" in hist and "closes" in hist:
            meta["price_history"] = [
                {"date": d, "close": c}
                for d, c in zip(hist["dates"], hist["closes"])
            ]

        # Fundamentals row (market cap, PE, 52-week range)
        fund = profile.get("fundamentals", {})
        quote = profile.get("quote", {})
        if fund and "error" not in fund:
            def _fmt_cap(cap):
                if not cap:
                    return "—"
                if cap >= 1e12:
                    return f"${cap/1e12:.2f}T"
                if cap >= 1e9:
                    return f"${cap/1e9:.2f}B"
                return f"${cap/1e6:.0f}M"

            meta["fundamentals"] = {
                "market_cap": _fmt_cap(quote.get("market_cap")),
                "pe_ratio":   f"{quote.get('pe_ratio'):.1f}" if quote.get("pe_ratio") else "—",
                "52w_high":   f"${quote.get('week_52_high', '—')}",
                "52w_low":    f"${quote.get('week_52_low', '—')}",
            }

        return meta

    def _fetch_market_overview(self) -> dict:
        """Fetches quotes for key market benchmarks."""
        overview = {}
        for name, ticker in _BENCHMARKS.items():
            quote = get_stock_quote.invoke({"ticker": ticker})
            if "error" not in quote:
                overview[name] = quote
        return overview

    # ------------------------------------------------------------------
    # Ticker extraction
    # ------------------------------------------------------------------

    def _extract_tickers(self, query: str) -> list[str]:
        """
        Extracts ticker symbols or company names from the query.
        Handles: uppercase tickers, company names, and typo correction.
        """
        tickers = []
        seen = set()

        # 1. Direct ticker patterns (2-5 uppercase letters)
        for match in re.finditer(r"\b([A-Z]{2,5})\b", query):
            candidate = match.group(1)
            # Skip common English words that look like tickers
            if candidate in {"I", "A", "MY", "WE", "DO", "IT", "IS", "AT", "BE",
                             "OR", "AN", "OF", "IN", "ON", "UP", "TO", "IF"}:
                continue
            corrected = suggest_ticker_correction(candidate) or candidate
            if corrected not in seen:
                tickers.append(corrected)
                seen.add(corrected)

        # 2. Company name resolution for words not matched as tickers
        words = query.split()
        for i in range(len(words)):
            for length in (3, 2, 1):  # try 3-word, 2-word, 1-word phrases
                phrase = " ".join(words[i: i + length])
                resolved = resolve_name_to_ticker(phrase)
                if resolved and resolved not in seen:
                    tickers.append(resolved)
                    seen.add(resolved)
                    break

        # 3. Filter to only known tickers (avoid false positives)
        known = [t for t in tickers if is_in_universe(t)]
        return known if known else tickers[:3]  # cap at 3 to avoid overloading

    # ------------------------------------------------------------------
    # Formatting
    # ------------------------------------------------------------------

    def _format_market_data(self, market_data: dict) -> str:
        """Formats fetched market data into a readable block for the LLM prompt."""
        sections = []

        for key, data in market_data.items():
            if key == "market_overview":
                lines = ["=== Market Overview ==="]
                for index_name, quote in data.items():
                    change = quote.get("change_pct", "N/A")
                    price = quote.get("price", "N/A")
                    lines.append(f"  {index_name}: {price} ({change:+.2f}%)"
                                 if isinstance(change, float) else
                                 f"  {index_name}: {price}")
                sections.append("\n".join(lines))

            else:
                ticker = key
                quote = data.get("quote", {})
                fund = data.get("fundamentals", {})
                hist = data.get("history_3m", {})
                news = data.get("news", {})
                indexes = data.get("indexes", [])

                lines = [f"=== {quote.get('name', ticker)} ({ticker}) ==="]

                if "error" in quote:
                    lines.append(f"  Error: {quote['error']}")
                    if quote.get("correction_note"):
                        lines.append(f"  Note: {quote['correction_note']}")
                else:
                    lines += [
                        f"  Price: ${quote.get('price', 'N/A')}  "
                        f"Change: {quote.get('change_pct', 'N/A'):+.2f}%",
                        f"  52-Week Range: ${quote.get('week_52_low')} – ${quote.get('week_52_high')}",
                        f"  Volume: {quote.get('volume', 'N/A'):,}" if isinstance(quote.get('volume'), int) else "",
                        f"  Index Membership: {', '.join(indexes) if indexes else 'Not in tracked indexes'}",
                    ]
                    if fund and "error" not in fund:
                        lines += [
                            f"  Sector: {fund.get('sector', 'N/A')}",
                            f"  PE Ratio: {fund.get('pe_ratio', 'N/A')}",
                            f"  Beta: {fund.get('beta', 'N/A')}",
                            f"  Dividend Yield: {fund.get('dividend_yield', 'N/A')}%"
                            if fund.get('dividend_yield') else "  Dividend Yield: N/A",
                            f"  Description: {fund.get('description', '')}",
                        ]
                    if hist and "error" not in hist:
                        lines.append(
                            f"  3-Month Return: {hist.get('period_return_pct', 'N/A'):+.2f}%"
                        )
                    if news and news.get("news"):
                        lines.append("  Recent Headlines:")
                        for item in news["news"]:
                            lines.append(f"    - {item['title']} ({item['publisher']})")

                sections.append("\n".join(filter(None, lines)))

        return "\n\n".join(sections)
