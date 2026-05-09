"""
Tests for the preprocessor node: profanity guard, spell-check pre-filter,
LLM spell-correction, correction-note builder, and graph routing.
All LLM calls are mocked — no API key or network access needed.
"""
import pytest
from unittest.mock import MagicMock, patch

from src.workflow.preprocessor import (
    _has_misspellings,
    _build_correction_note,
    make_preprocessor_node,
)
from src.workflow.state import AgentState


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_state(query: str) -> AgentState:
    return {
        "query": query,
        "agent": "", "agents": [], "response": "", "history": [],
        "metadata": {}, "error": None,
        "portfolio_tickers": None, "goal_profile": None,
        "sub_responses": [], "query_correction_note": None,
        "portfolio_holdings": None,
    }


def _make_llm(corrected: str = "") -> MagicMock:
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content=corrected)
    return llm


# ---------------------------------------------------------------------------
# _has_misspellings — offline pre-filter
# ---------------------------------------------------------------------------

class TestHasMisspellings:

    def test_clean_query_no_misspellings(self):
        assert _has_misspellings("What is compound interest?") is False

    def test_obvious_typo_detected(self):
        assert _has_misspellings("I want to retierment plan") is True

    def test_allcaps_tickers_skipped(self):
        # AAPL, TSLA, ETF are ALL-CAPS — should not be flagged
        assert _has_misspellings("Should I buy AAPL or TSLA ETF?") is False

    def test_domain_words_not_flagged(self):
        assert _has_misspellings("How does rebalancing and diversification work?") is False

    def test_numbers_and_currency_skipped(self):
        assert _has_misspellings("Invest $5,000 in a 401k with 7% return") is False

    def test_short_clean_query(self):
        assert _has_misspellings("What is DCA?") is False


# ---------------------------------------------------------------------------
# _build_correction_note — diff builder
# ---------------------------------------------------------------------------

class TestBuildCorrectionNote:

    def test_single_correction(self):
        note = _build_correction_note("retierment plan", "retirement plan")
        assert note is not None
        assert "retierment" in note
        assert "retirement" in note

    def test_no_changes_returns_none(self):
        assert _build_correction_note("same query", "same query") is None

    def test_case_difference_ignored(self):
        # Only casing changed — should return None (not a real correction)
        assert _build_correction_note("Roth IRA", "roth ira") is None

    def test_multiple_corrections(self):
        note = _build_correction_note("invst in stokcs", "invest in stocks")
        assert note is not None
        assert "→" in note

    def test_punctuation_stripped_in_comparison(self):
        # Trailing punctuation should not count as a change
        note = _build_correction_note("retirement.", "retirement.")
        assert note is None


# ---------------------------------------------------------------------------
# Preprocessor node — profanity gate
# ---------------------------------------------------------------------------

class TestPreprocessorProfanity:

    def test_profane_query_blocked(self):
        llm = _make_llm()
        node, route = make_preprocessor_node(llm)
        # Use a word that better_profanity definitely flags and is not in the whitelist
        result = node(_make_state("This is bullshit investing advice"))
        assert result["error"] == "profanity"
        assert result["response"] != ""
        assert result["query_correction_note"] is None

    def test_route_returns_blocked_on_profanity(self):
        llm = _make_llm()
        node, route = make_preprocessor_node(llm)
        state = _make_state("This is bullshit investing advice")
        state.update(node(state))
        assert route(state) == "blocked"

    def test_whitelisted_mild_word_not_blocked(self):
        # "damn" is explicitly in the whitelist — should pass through
        llm = _make_llm("This damn market is volatile")
        node, route = make_preprocessor_node(llm)
        result = node(_make_state("This damn market is volatile"))
        assert result.get("error") != "profanity"

    def test_clean_query_not_blocked(self):
        llm = _make_llm("What is an ETF?")
        node, route = make_preprocessor_node(llm)
        result = node(_make_state("What is an ETF?"))
        assert result.get("error") != "profanity"


# ---------------------------------------------------------------------------
# Preprocessor node — spell correction
# ---------------------------------------------------------------------------

class TestPreprocessorSpellCorrection:

    def test_clean_query_skips_llm(self):
        """No misspellings → LLM should never be called."""
        llm = _make_llm()
        node, _ = make_preprocessor_node(llm)
        node(_make_state("What is compound interest?"))
        llm.invoke.assert_not_called()

    def test_typo_triggers_llm_correction(self):
        llm = _make_llm("What is retirement planning?")
        node, _ = make_preprocessor_node(llm)
        result = node(_make_state("What is retierment planning?"))
        assert result["query"] == "What is retirement planning?"
        llm.invoke.assert_called_once()

    def test_correction_note_set_when_changed(self):
        llm = _make_llm("What is retirement planning?")
        node, _ = make_preprocessor_node(llm)
        result = node(_make_state("What is retierment planning?"))
        assert result["query_correction_note"] is not None
        assert "retirement" in result["query_correction_note"]

    def test_no_correction_note_when_unchanged(self):
        """LLM returns exact same text → note should be None."""
        original = "What is retierment?"
        llm = _make_llm(original)   # LLM returns identical text
        node, _ = make_preprocessor_node(llm)
        result = node(_make_state(original))
        assert result["query_correction_note"] is None

    def test_llm_timeout_falls_back_to_original(self):
        """If spell-correction LLM hangs, original query is preserved."""
        from concurrent.futures import TimeoutError as FuturesTimeout
        llm = MagicMock()
        # Simulate a timeout by making invoke hang (we patch future.result instead)
        with patch(
            "src.workflow.preprocessor.ThreadPoolExecutor"
        ) as mock_pool_cls:
            mock_pool = MagicMock()
            mock_pool_cls.return_value.__enter__.return_value = mock_pool
            future = MagicMock()
            future.result.side_effect = FuturesTimeout()
            mock_pool.submit.return_value = future

            node, _ = make_preprocessor_node(llm)
            result = node(_make_state("What is retierment planning?"))

        assert "retierment" in result["query"]   # original preserved

    def test_llm_returns_much_longer_text_falls_back(self):
        """Sanity guard: if corrected text is 3× longer, discard and keep original."""
        original = "retierment"
        bloated = "a" * (len(original) * 4)
        llm = _make_llm(bloated)
        node, _ = make_preprocessor_node(llm)
        result = node(_make_state(original))
        assert result["query"] == original

    def test_bedrock_list_content_normalised(self):
        """LLM returning a list of content blocks (Bedrock format) is handled correctly."""
        llm = MagicMock()
        llm.invoke.return_value = MagicMock(content=[
            {"type": "text", "text": "What is retirement planning?"}
        ])
        node, _ = make_preprocessor_node(llm)
        result = node(_make_state("What is retierment planning?"))
        assert result["query"] == "What is retirement planning?"


# ---------------------------------------------------------------------------
# Route function
# ---------------------------------------------------------------------------

class TestRouteAfterPreprocess:

    def test_ok_route_on_clean_query(self):
        llm = _make_llm("What is an ETF?")
        node, route = make_preprocessor_node(llm)
        state = _make_state("What is an ETF?")
        state.update(node(state))
        assert route(state) == "ok"

    def test_blocked_route_on_profanity(self):
        llm = _make_llm()
        node, route = make_preprocessor_node(llm)
        state = _make_state("This is bullshit investing advice")
        state.update(node(state))
        assert route(state) == "blocked"
