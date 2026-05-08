import re
import logging
from src.core.base_agent import BaseAgent
from src.rag.retriever import retrieve, format_context
from src.data.ticker_universe import (
    resolve_name_to_ticker,
    suggest_ticker_correction,
    get_company_info,
)
from src.utils.market_tools import get_stock_quote, get_multiple_quotes
from src.utils.portfolio_calculator import (
    Holding,
    calculate_metrics,
    format_metrics_summary,
)
from src.mcp_server.client import mcp_get_multiple_prices

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an expert portfolio analysis assistant providing educational \
insights about investment portfolios.

Given a portfolio metrics summary, your job is to:
1. Explain what the numbers mean in plain English.
2. Highlight diversification strengths and weaknesses by sector and asset type.
3. Comment on the risk level relative to common investor profiles \
(conservative, moderate, aggressive).
4. Suggest general educational improvements (e.g., "Adding international exposure \
could reduce home-country bias") — never recommend specific securities as "the best".
5. Reference the knowledge base context to support your commentary with citations.

Important rules:
- Never recommend specific stocks, funds, or brokers as the best choice.
- Frame all suggestions as educational observations, not personalised advice.
- Use clear headings and bullet points for readability.
- If portfolio data is missing or incomplete, ask the user for the required information.
- When a ticker correction was made, mention it clearly at the top of your response.
"""

# Matches: "10 shares of AAPL", "10 AAPL", "AAPL: 10 shares", "10 Apple"
_SHARES_TICKER   = re.compile(r"(\d+\.?\d*)\s+shares?\s+of\s+([A-Za-z\s]{2,30}?)(?=[,\.\n]|$)", re.IGNORECASE)
_SHARES_SYMBOL   = re.compile(r"(\d+\.?\d*)\s+([A-Z]{2,5})\b")
_SYMBOL_SHARES   = re.compile(r"\b([A-Z]{2,5})\s*[:\-]\s*(\d+\.?\d*)\s*shares?", re.IGNORECASE)
_PURCHASE_PRICE  = re.compile(r"\b([A-Z]{2,5})\b.*?(?:bought|purchased|at|@)\s*\$?\s*(\d+\.?\d*)", re.IGNORECASE)


class PortfolioAnalysisAgent(BaseAgent):
    """
    Analyses user portfolios: parses holdings from natural language, resolves
    company names to tickers, validates/corrects tickers via S&P 500 data,
    fetches live prices via yfinance tools, and provides educational commentary.
    """

    name = "portfolio_analysis"
    description = (
        "Analyses a user's investment portfolio. Accepts holdings as natural language "
        "(e.g., '10 shares of Apple, 5 MSFT, 20 BND'). Returns allocation breakdown, "
        "risk assessment, diversification score, and educational commentary. "
        "Also answers general portfolio education questions."
    )

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT

    def process(self, query: str, context: str = "", history: list = None) -> str | tuple[str, dict]:
        """
        Returns:
          - str when no holdings are found (general portfolio education)
          - tuple[str, dict] when holdings are parsed: (response, {"portfolio_tickers": [...]})
            so the caller can persist the ticker list for future queries.
        """
        holdings_raw, corrections = self._parse_holdings(query)

        if not holdings_raw:
            # No portfolio data — treat as a general portfolio education question
            if not context:
                chunks = retrieve(query, category="portfolio")
                context = format_context(chunks)
            response = self._safe_invoke(query, context, history)
            return self.add_disclaimer(response)

        # Fetch live prices via MCP (get_live_price); fall back to direct tool
        # if MCP is unavailable (mcp_get_multiple_prices returns {} entries).
        tickers = [h["ticker"] for h in holdings_raw]
        mcp_quotes = mcp_get_multiple_prices(tickers)

        # Build quote map from MCP results; for any ticker where MCP returned
        # {} or an error, fall back to the direct get_stock_quote tool.
        quote_map: dict = {}
        for h, mq in zip(holdings_raw, mcp_quotes):
            ticker = h["ticker"]
            if mq and "error" not in mq and mq.get("price") is not None:
                # Normalise MCP result key (prev_close → previous_close) for
                # downstream compatibility, then store under ticker.
                quote_map[ticker] = {**mq, "previous_close": mq.get("prev_close")}
            else:
                # MCP unavailable for this ticker — use direct tool
                direct = get_stock_quote.invoke({"ticker": ticker})
                if "error" not in direct:
                    quote_map[ticker] = direct
                    log.debug("Portfolio: MCP miss for %s — used direct tool", ticker)

        # Build Holding objects for successfully priced tickers
        holdings = []
        failed = []
        for h in holdings_raw:
            ticker = h["ticker"]
            if ticker not in quote_map:
                failed.append(ticker)
                continue
            holdings.append(Holding(
                ticker=ticker,
                shares=h["shares"],
                current_price=quote_map[ticker]["price"],
                purchase_price=h.get("purchase_price", 0.0),
                sector=h.get("sector", "Unknown"),
            ))

        if not holdings:
            return self.add_disclaimer(
                "I wasn't able to fetch current prices for any of the tickers provided. "
                "Please check the symbols and try again."
            )

        metrics = calculate_metrics(holdings)
        metrics_summary = format_metrics_summary(metrics)

        # Build correction notice if any tickers were fixed or failed
        notices = []
        for original, corrected in corrections.items():
            notices.append(f"- '{original}' was corrected to '{corrected}'")
        for f in failed:
            notices.append(f"- '{f}' could not be priced and was excluded")
        correction_block = (
            "**Ticker notices:**\n" + "\n".join(notices) + "\n\n"
            if notices else ""
        )

        # RAG context for educational commentary
        if not context:
            chunks = retrieve(query, category="portfolio")
            context = format_context(chunks)

        augmented_query = (
            f"{correction_block}"
            f"Please analyse this portfolio and provide educational insights:\n\n"
            f"{metrics_summary}\n\n"
            f"User's original question: {query}"
        )

        response = self._safe_invoke(augmented_query, context, history)
        text = self.add_disclaimer(response)
        # Return tickers + full holdings so the caller can persist them for future queries
        priced_tickers = [h.ticker for h in holdings]
        holdings_data = [
            {
                "ticker": h.ticker,
                "shares": h.shares,
                "purchase_price": h.purchase_price,
                "sector": h.sector,
            }
            for h in holdings
        ]
        return text, {"portfolio_tickers": priced_tickers, "portfolio_holdings": holdings_data}

    # ------------------------------------------------------------------
    # Parsing helpers
    # ------------------------------------------------------------------

    def _parse_holdings(self, text: str) -> tuple[list[dict], dict]:
        """
        Extracts holdings from natural language.
        Returns (holdings_list, corrections_dict).
        corrections_dict maps original_input → corrected_ticker.
        """
        raw: dict[str, dict] = {}   # ticker → holding dict
        corrections: dict[str, str] = {}

        def _add(shares: float, identifier: str):
            identifier = identifier.strip()
            ticker, original = self._resolve_identifier(identifier)
            if not ticker:
                return
            if original and original != ticker:
                corrections[original] = ticker
            if ticker not in raw:
                raw[ticker] = {
                    "ticker": ticker,
                    "shares": shares,
                    "purchase_price": 0.0,
                    "sector": self._get_sector(ticker),
                }

        # Pattern 1: "10 shares of Apple" or "10 shares of AAPL"
        for m in _SHARES_TICKER.finditer(text):
            _add(float(m.group(1)), m.group(2))

        # Pattern 2: "10 AAPL"
        for m in _SHARES_SYMBOL.finditer(text):
            _add(float(m.group(1)), m.group(2))

        # Pattern 3: "AAPL: 10 shares"
        for m in _SYMBOL_SHARES.finditer(text):
            _add(float(m.group(2)), m.group(1))

        # Extract purchase prices
        for m in _PURCHASE_PRICE.finditer(text):
            original = m.group(1).upper()
            price = float(m.group(2))
            # Match back to corrected ticker if applicable
            ticker = corrections.get(original, original)
            if ticker in raw:
                raw[ticker]["purchase_price"] = price

        return list(raw.values()), corrections

    def _resolve_identifier(self, identifier: str) -> tuple[str | None, str | None]:
        """
        Resolves an identifier (ticker or company name) to a canonical ticker.
        Returns (resolved_ticker, original_input_if_corrected).
        """
        identifier = identifier.strip()

        # If it looks like a ticker (2-5 uppercase chars) — check ORIGINAL
        # not identifier.upper(), so "Apple" goes through company name resolution
        # instead of being treated as ticker "APPLE" and fuzzy-corrected to "PPL".
        if re.match(r"^[A-Z]{2,5}$", identifier):
            ticker = identifier.upper()
            correction = suggest_ticker_correction(ticker)
            if correction and correction != ticker:
                return correction, ticker
            return ticker, None

        # Try resolving as a company name
        resolved = resolve_name_to_ticker(identifier)
        if resolved:
            return resolved, identifier

        # Last resort: treat as ticker as-is
        return identifier.upper() if len(identifier) <= 5 else None, None

    def _get_sector(self, ticker: str) -> str:
        info = get_company_info(ticker)
        return info["sector"] if info else "Unknown"
