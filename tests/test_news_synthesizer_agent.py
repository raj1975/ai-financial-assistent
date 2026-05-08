import pytest
from unittest.mock import MagicMock, patch
from src.agents.news_synthesizer_agent import NewsSynthesizerAgent
from src.utils.news_fetcher import (
    _tag_topics, _extract_tickers_from_text,
    get_trending_tickers, aggregate_news,
)
from src.core.base_agent import DISCLAIMER


@pytest.fixture
def mock_llm():
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(
        content='[{"title": "Apple hits record", "sentiment": "Bullish", "impact_score": 4}]'
    )
    return llm


@pytest.fixture
def agent(mock_llm):
    return NewsSynthesizerAgent(llm=mock_llm)


@pytest.fixture
def sample_articles():
    return [
        {
            "title": "Apple hits record services revenue",
            "publisher": "Reuters",
            "link": "https://reuters.com",
            "published": "2024-01-15 09:00 UTC",
            "pub_dt": None,
            "summary": "Apple reported record services revenue beating analyst expectations.",
            "topics": ["Earnings"],
            "tickers": ["AAPL"],
            "source_ticker": "^GSPC",
            "sentiment": None,
            "impact_score": None,
        },
        {
            "title": "Fed signals rate cuts later this year",
            "publisher": "Bloomberg",
            "link": "https://bloomberg.com",
            "published": "2024-01-15 10:00 UTC",
            "pub_dt": None,
            "summary": "Federal Reserve signals potential rate cuts in the second half of 2024.",
            "topics": ["Fed/Rates"],
            "tickers": [],
            "source_ticker": "^GSPC",
            "sentiment": None,
            "impact_score": None,
        },
    ]


class TestNewsFetcher:

    def test_tag_topics_earnings(self):
        topics = _tag_topics("Apple beats earnings expectations")
        assert "Earnings" in topics

    def test_tag_topics_fed(self):
        topics = _tag_topics("Federal Reserve raises interest rate")
        assert "Fed/Rates" in topics

    def test_tag_topics_ma(self):
        topics = _tag_topics("Microsoft acquires gaming company in $10B deal")
        assert "M&A" in topics

    def test_tag_topics_defaults_to_general(self):
        topics = _tag_topics("Stock market update")
        assert topics == ["General"]

    def test_extract_tickers_from_text(self):
        tickers = _extract_tickers_from_text("AAPL and MSFT both rose today")
        assert "AAPL" in tickers
        assert "MSFT" in tickers

    def test_extract_tickers_skips_common_words(self):
        tickers = _extract_tickers_from_text("The CEO of US company said GDP grew")
        assert "CEO" not in tickers
        assert "GDP" not in tickers
        assert "US" not in tickers

    def test_get_trending_tickers(self, sample_articles):
        sample_articles[0]["tickers"] = ["AAPL", "MSFT"]
        sample_articles[1]["tickers"] = ["AAPL"]
        trending = get_trending_tickers(sample_articles)
        tickers = [t[0] for t in trending]
        assert tickers[0] == "AAPL"  # Most mentioned

    def test_get_trending_tickers_empty(self):
        assert get_trending_tickers([]) == []

    @patch("src.utils.news_fetcher.fetch_news_for_tickers")
    def test_aggregate_news_deduplicates(self, mock_fetch):
        duplicate = {
            "title": "Same news", "publisher": "X", "link": "", "published": "",
            "pub_dt": None, "summary": "", "topics": [], "tickers": [],
            "source_ticker": "^GSPC", "sentiment": None, "impact_score": None,
        }
        mock_fetch.return_value = [duplicate, duplicate]
        result = aggregate_news(max_total=10)
        titles = [a["title"] for a in result]
        assert titles.count("Same news") == 1

    @patch("src.utils.news_fetcher.fetch_news_for_tickers")
    def test_aggregate_news_portfolio_first(self, mock_fetch):
        portfolio_article = {
            "title": "Portfolio stock news", "publisher": "X", "link": "",
            "published": "", "pub_dt": None, "summary": "", "topics": [],
            "tickers": ["AAPL"], "source_ticker": "AAPL",
            "sentiment": None, "impact_score": None,
        }
        market_article = {
            "title": "Market news", "publisher": "Y", "link": "",
            "published": "", "pub_dt": None, "summary": "", "topics": [],
            "tickers": [], "source_ticker": "^GSPC",
            "sentiment": None, "impact_score": None,
        }
        mock_fetch.side_effect = [[portfolio_article], [market_article]]
        result = aggregate_news(portfolio_tickers=["AAPL"], max_total=10)
        assert result[0]["title"] == "Portfolio stock news"


class TestNewsSynthesizerAgent:

    def test_agent_identity(self, agent):
        assert agent.name == "news_synthesizer"
        assert "news" in agent.description.lower()

    def test_available_sectors(self, agent):
        sectors = agent.get_available_sectors()
        assert "Information Technology" in sectors
        assert "Health Care" in sectors
        assert len(sectors) == 11

    @patch("src.agents.news_synthesizer_agent.aggregate_news")
    @patch("src.agents.news_synthesizer_agent.retrieve")
    @patch("src.agents.news_synthesizer_agent.format_context")
    def test_process_returns_expected_keys(
        self, mock_fmt, mock_retrieve, mock_agg, agent, sample_articles
    ):
        mock_agg.return_value = sample_articles
        mock_retrieve.return_value = []
        mock_fmt.return_value = ""
        # Second LLM call for briefing
        agent.llm.invoke.side_effect = [
            MagicMock(content='[{"title": "Apple hits record services revenue", "sentiment": "Bullish", "impact_score": 4}, {"title": "Fed signals rate cuts later this year", "sentiment": "Neutral", "impact_score": 5}]'),
            MagicMock(content="Markets are mixed today with earnings season in focus."),
        ]
        result = agent.process("What's driving markets today?")
        assert "articles" in result
        assert "briefing" in result
        assert "trending" in result
        assert "sector_filter" in result

    @patch("src.agents.news_synthesizer_agent.aggregate_news")
    @patch("src.agents.news_synthesizer_agent.retrieve")
    @patch("src.agents.news_synthesizer_agent.format_context")
    def test_process_empty_news_returns_message(
        self, mock_fmt, mock_retrieve, mock_agg, agent
    ):
        mock_agg.return_value = []
        mock_retrieve.return_value = []
        mock_fmt.return_value = ""
        result = agent.process("What's in the news?")
        assert result["articles"] == []
        assert "No news available" in result["briefing"]

    @patch("src.agents.news_synthesizer_agent.aggregate_news")
    @patch("src.agents.news_synthesizer_agent.retrieve")
    @patch("src.agents.news_synthesizer_agent.format_context")
    def test_briefing_contains_disclaimer(
        self, mock_fmt, mock_retrieve, mock_agg, agent, sample_articles
    ):
        mock_agg.return_value = sample_articles
        mock_retrieve.return_value = []
        mock_fmt.return_value = ""
        agent.llm.invoke.side_effect = [
            MagicMock(content='[{"title": "Apple hits record services revenue", "sentiment": "Bullish", "impact_score": 4}]'),
            MagicMock(content="Markets are up today."),
        ]
        result = agent.process("Summarise today's news")
        assert DISCLAIMER in result["briefing"]

    def test_classify_articles_fallback_on_bad_json(self, agent, sample_articles):
        agent.llm.invoke.return_value = MagicMock(content="Not valid JSON at all")
        classified = agent._classify_articles(sample_articles)
        for article in classified:
            assert article["sentiment"] == "Neutral"
            assert article["impact_score"] == 2

    def test_classify_articles_sets_sentiment(self, agent, sample_articles):
        agent.llm.invoke.return_value = MagicMock(
            content='[{"title": "Apple hits record services revenue", "sentiment": "Bullish", "impact_score": 4}, '
                    '{"title": "Fed signals rate cuts later this year", "sentiment": "Neutral", "impact_score": 5}]'
        )
        classified = agent._classify_articles(sample_articles)
        sentiments = {a["title"]: a["sentiment"] for a in classified}
        assert sentiments["Apple hits record services revenue"] == "Bullish"
        assert sentiments["Fed signals rate cuts later this year"] == "Neutral"

    def test_format_news_for_llm(self, agent, sample_articles):
        sample_articles[0]["sentiment"] = "Bullish"
        sample_articles[0]["impact_score"] = 4
        sample_articles[1]["sentiment"] = "Neutral"
        sample_articles[1]["impact_score"] = 5
        formatted = agent._format_news_for_llm(sample_articles)
        assert "Bullish" in formatted
        assert "Neutral" in formatted
        assert "4/5" in formatted
        assert "Reuters" in formatted

    @patch("src.agents.news_synthesizer_agent.aggregate_news")
    @patch("src.agents.news_synthesizer_agent.retrieve")
    @patch("src.agents.news_synthesizer_agent.format_context")
    def test_process_with_portfolio_tickers(
        self, mock_fmt, mock_retrieve, mock_agg, agent, sample_articles
    ):
        mock_agg.return_value = sample_articles
        mock_retrieve.return_value = []
        mock_fmt.return_value = ""
        agent.llm.invoke.side_effect = [
            MagicMock(content='[]'),
            MagicMock(content="Portfolio news summary."),
        ]
        result = agent.process(
            "Any news about my stocks?",
            portfolio_tickers=["AAPL", "MSFT"]
        )
        mock_agg.assert_called_once_with(
            portfolio_tickers=["AAPL", "MSFT"],
            sector_filter=None,
            max_total=10,
        )
        assert "articles" in result
