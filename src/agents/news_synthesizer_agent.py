import json
import logging
from src.core.base_agent import BaseAgent
from src.rag.retriever import retrieve, format_context
from src.utils.news_fetcher import (
    aggregate_news,
    fetch_market_news,
    fetch_sector_news,
    fetch_portfolio_news,
    get_trending_tickers,
    _SECTOR_ETF_MAP,
)

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a financial news analyst and educator.

You will be given a list of recent financial news headlines that have already been \
classified with sentiment (Bullish/Bearish/Neutral) and impact scores (1–5). \
Your job is to write a clear, readable market briefing — NOT to re-classify the articles.

Your tasks:
1. **Daily Briefing** — write a 3–5 sentence market summary synthesising the key themes
   across all headlines. Be objective, balanced, and educational.
2. **Answer user questions** about specific news items or market themes if asked.

Guidelines:
- Write in plain prose — no JSON, no bullet lists of scores
- Base all analysis strictly on the provided headlines — do not fabricate news
- Explain financial jargon when used (e.g., define "yield curve inversion" if mentioned)
- Clearly label opinions vs. reported facts
- Never predict specific price movements
- Always note when news is from a specific date (may not be current)
"""

_CLASSIFY_PROMPT = """Classify each headline below. Return ONLY a JSON array with this format:
[{{"title": "...", "sentiment": "Bullish|Bearish|Neutral", "impact_score": 1-5}}]

Headlines:
{headlines}
"""


class NewsSynthesizerAgent(BaseAgent):
    """
    Aggregates Yahoo Finance news, classifies sentiment and impact,
    surfaces trending tickers, and delivers a daily market briefing.

    Dashboard features:
    - Top 10 headlines with sentiment and impact score
    - Daily market briefing (synthesised summary)
    - Trending tickers across all news
    - Sector-filtered news
    - Portfolio-aware prioritisation
    """

    name = "news_synthesizer"
    description = (
        "Fetches and synthesises top financial news from Yahoo Finance. "
        "Provides sentiment analysis (Bullish/Bearish/Neutral), market impact scores, "
        "a daily market briefing, trending ticker extraction, and sector/portfolio-aware "
        "news filtering."
    )

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT

    def process(
        self,
        query: str,
        context: str = "",
        history: list = None,
        portfolio_tickers: list[str] | None = None,
        sector_filter: str | None = None,
        max_articles: int = 10,
    ) -> dict:
        """
        Fetches, classifies, and synthesises news.

        Args:
            query:             User question (e.g., "What's driving markets today?")
            context:           Optional pre-fetched RAG context.
            history:           Conversation history.
            portfolio_tickers: User's holdings for personalised prioritisation.
            sector_filter:     GICS sector name to filter news (e.g., "Health Care").
            max_articles:      Max headlines to fetch and return (default 10).

        Returns:
            dict with keys:
              - articles:      List of classified news articles for the dashboard
              - briefing:      LLM-generated market summary string
              - trending:      List of (ticker, count) trending tickers
              - sector_filter: The sector filter applied (if any)
        """
        # 1. Fetch news
        articles = aggregate_news(
            portfolio_tickers=portfolio_tickers,
            sector_filter=sector_filter,
            max_total=max_articles,
        )

        if not articles:
            return {
                "articles": [],
                "briefing": "No news available at the moment. Please try again shortly.",
                "trending": [],
                "sector_filter": sector_filter,
            }

        # 2. Classify sentiment and impact with LLM
        classified_articles = self._classify_articles(articles)

        # 3. RAG context for educational framing
        if not context:
            chunks = retrieve(query, category="market")
            context = format_context(chunks)

        # 4. Generate briefing + answer user question
        news_block = self._format_news_for_llm(classified_articles)
        augmented_query = (
            f"Here are today's top financial headlines with classifications:\n\n"
            f"{news_block}\n\n"
            f"User question: {query}"
        )

        briefing_raw = self._safe_invoke(augmented_query, context, history)
        briefing = self.add_disclaimer(briefing_raw)

        # 5. Trending tickers
        trending = get_trending_tickers(classified_articles)

        return {
            "articles": classified_articles,
            "briefing": briefing,
            "trending": trending,
            "sector_filter": sector_filter,
        }

    def get_available_sectors(self) -> list[str]:
        """Returns the list of sectors available for filtering."""
        return sorted(_SECTOR_ETF_MAP.keys())

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _classify_articles(self, articles: list[dict]) -> list[dict]:
        """
        Sends headlines to LLM for sentiment and impact scoring.
        Falls back to Neutral / score=2 if parsing fails.
        """
        headlines = "\n".join(
            f"- {a['title']}" for a in articles
        )
        prompt = _CLASSIFY_PROMPT.format(headlines=headlines)

        try:
            from langchain_core.messages import HumanMessage
            # Use callbacks=[] so this intermediate JSON call is NOT picked up
            # by LangGraph's streaming mechanism (which would surface raw JSON
            # to the user instead of the final briefing).
            response = self.llm.invoke(
                [HumanMessage(content=prompt)],
                config={"callbacks": []},
            )
            raw = response.content.strip()

            # Extract JSON block from response
            if "```json" in raw:
                raw = raw.split("```json")[1].split("```")[0].strip()
            elif "```" in raw:
                raw = raw.split("```")[1].split("```")[0].strip()

            classifications = json.loads(raw)
            class_map = {c["title"]: c for c in classifications}

            for article in articles:
                cls = class_map.get(article["title"], {})
                article["sentiment"] = cls.get("sentiment", "Neutral")
                article["impact_score"] = cls.get("impact_score", 2)

        except Exception as e:
            log.warning(f"Sentiment classification failed: {e} — using defaults")
            for article in articles:
                article["sentiment"] = "Neutral"
                article["impact_score"] = 2

        return articles

    def _format_news_for_llm(self, articles: list[dict]) -> str:
        """Formats classified articles into a compact block for the LLM."""
        lines = []
        for i, a in enumerate(articles, 1):
            sentiment = a.get("sentiment", "Neutral")
            impact = a.get("impact_score", "N/A")
            topics = ", ".join(a.get("topics", []))
            lines.append(
                f"{i}. [{sentiment} | Impact: {impact}/5 | {topics}]\n"
                f"   {a['title']}\n"
                f"   Source: {a['publisher']} | {a['published']}"
                + (f"\n   Summary: {a['summary']}" if a.get("summary") else "")
            )
        return "\n\n".join(lines)
