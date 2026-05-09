"""
Tests for the preprocessor node: sensitive data guard, profanity guard,
spell-check pre-filter, LLM spell-correction, correction-note builder,
and graph routing.
All LLM calls are mocked — no API key or network access needed.
"""
import pytest
from unittest.mock import MagicMock, patch

from src.workflow.preprocessor import (
    _has_misspellings,
    _build_correction_note,
    _detect_sensitive,
    _is_out_of_scope,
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
# Sensitive data detection (_detect_sensitive)
# ---------------------------------------------------------------------------

class TestDetectSensitive:

    def test_ssn_dashes_detected(self):
        assert _detect_sensitive("My SSN is 123-45-6789") is not None

    def test_ssn_spaces_detected(self):
        assert _detect_sensitive("My SSN is 123 45 6789") is not None

    def test_credit_card_detected(self):
        assert _detect_sensitive("Card number 4111 1111 1111 1111") is not None

    def test_email_detected(self):
        assert _detect_sensitive("Email me at john.doe@example.com") is not None

    def test_us_phone_detected(self):
        assert _detect_sensitive("Call me at (555) 123-4567") is not None

    def test_anthropic_api_key_detected(self):
        assert _detect_sensitive("My key is sk-ant-api03-abcdefghij1234567890") is not None

    def test_aws_access_key_detected(self):
        assert _detect_sensitive("AWS key: AKIAIOSFODNN7EXAMPLE") is not None

    def test_google_api_key_detected(self):
        # AIza + exactly 35 alphanumeric chars = standard Google API key format
        assert _detect_sensitive("key=AIzaSyD-9tSrke72I6e5tABCD1234567890xyza") is not None

    def test_private_key_block_detected(self):
        assert _detect_sensitive("-----BEGIN RSA PRIVATE KEY-----\nMIIEo...") is not None

    def test_jwt_token_detected(self):
        jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
        assert _detect_sensitive(f"Token: {jwt}") is not None

    def test_password_pattern_detected(self):
        assert _detect_sensitive("My password is SuperSecret123") is not None

    def test_password_colon_detected(self):
        assert _detect_sensitive("password: hunter2") is not None

    def test_clean_financial_query_not_flagged(self):
        assert _detect_sensitive("What is my 401k contribution limit for 2025?") is None

    def test_ticker_not_flagged_as_api_key(self):
        assert _detect_sensitive("How is AAPL performing today?") is None

    def test_dollar_amount_not_flagged(self):
        assert _detect_sensitive("I want to invest $10,000 in index funds") is None

    def test_multiple_types_all_reported(self):
        result = _detect_sensitive("SSN 123-45-6789 email john@example.com")
        assert result is not None
        assert "SSN" in result
        assert "email address" in result


# ---------------------------------------------------------------------------
# Preprocessor node — sensitive data gate
# ---------------------------------------------------------------------------

class TestPreprocessorSensitiveData:

    def test_ssn_in_query_blocked(self):
        llm = _make_llm()
        node, route = make_preprocessor_node(llm)
        result = node(_make_state("My SSN is 123-45-6789, help with taxes"))
        assert result["error"] == "sensitive_data"
        assert "sensitive information" in result["response"].lower()

    def test_response_names_what_was_found(self):
        llm = _make_llm()
        node, route = make_preprocessor_node(llm)
        result = node(_make_state("Email me at test@example.com about my portfolio"))
        assert "email address" in result["response"]

    def test_route_returns_blocked_for_sensitive_data(self):
        llm = _make_llm()
        node, route = make_preprocessor_node(llm)
        state = _make_state("Card: 4111 1111 1111 1111")
        state.update(node(state))
        assert route(state) == "blocked"

    def test_sensitive_data_blocked_before_profanity_check(self):
        """Sensitive data check runs first — agents never reached."""
        llm = _make_llm()
        node, route = make_preprocessor_node(llm)
        result = node(_make_state("My SSN 123-45-6789 — help me retire"))
        assert result["error"] == "sensitive_data"
        llm.invoke.assert_not_called()

    def test_clean_query_not_blocked_as_sensitive(self):
        llm = _make_llm("What is a Roth IRA?")
        node, route = make_preprocessor_node(llm)
        result = node(_make_state("What is a Roth IRA?"))
        assert result.get("error") != "sensitive_data"

    def test_query_correction_note_none_when_blocked(self):
        llm = _make_llm()
        node, _ = make_preprocessor_node(llm)
        result = node(_make_state("My password is abc123, help with investing"))
        assert result["query_correction_note"] is None


# ---------------------------------------------------------------------------
# Out-of-scope detection (_is_out_of_scope)
# ---------------------------------------------------------------------------

class TestIsOutOfScope:

    # --- clearly out of scope ---
    def test_acting_is_out_of_scope(self):
        assert _is_out_of_scope("How do I get into acting?") is True

    def test_landscaping_is_out_of_scope(self):
        assert _is_out_of_scope("Best tips for landscaping my backyard") is True

    def test_java_programming_is_out_of_scope(self):
        assert _is_out_of_scope("How do I write a Java program?") is True

    def test_recipe_is_out_of_scope(self):
        assert _is_out_of_scope("Give me a recipe for chocolate cake") is True

    def test_travel_is_out_of_scope(self):
        assert _is_out_of_scope("How do I book a flight ticket to Paris?") is True

    def test_medical_diagnosis_is_out_of_scope(self):
        assert _is_out_of_scope("What are the symptoms of diabetes?") is True

    def test_workout_routine_is_out_of_scope(self):
        assert _is_out_of_scope("What is a good workout routine for beginners?") is True

    # --- finance signals override out-of-scope patterns ---
    def test_java_with_compound_interest_is_in_scope(self):
        # "Java" appears but "compound interest" is a finance signal → pass through
        assert _is_out_of_scope("How does Java calculate compound interest?") is False

    def test_cooking_with_investment_is_in_scope(self):
        assert _is_out_of_scope("What are the best investments for my cooking business?") is False

    # --- finance queries always pass ---
    def test_etf_question_is_in_scope(self):
        assert _is_out_of_scope("What is an ETF?") is False

    def test_retirement_question_is_in_scope(self):
        assert _is_out_of_scope("When can I retire with $500k?") is False

    def test_tax_question_is_in_scope(self):
        assert _is_out_of_scope("What is the capital gains tax rate for 2025?") is False

    def test_stock_question_is_in_scope(self):
        assert _is_out_of_scope("How is AAPL stock performing?") is False

    def test_crypto_question_is_in_scope(self):
        assert _is_out_of_scope("Should I invest in Bitcoin?") is False

    def test_general_ambiguous_query_passes(self):
        # No clear out-of-scope signal and no finance signal → let router decide
        assert _is_out_of_scope("What do you think about the future?") is False


# ---------------------------------------------------------------------------
# Preprocessor node — out-of-scope gate
# ---------------------------------------------------------------------------

class TestPreprocessorOutOfScope:

    def test_acting_query_blocked(self):
        llm = _make_llm()
        node, route = make_preprocessor_node(llm)
        result = node(_make_state("How do I get into acting?"))
        assert result["error"] == "out_of_scope"

    def test_response_is_finnie_corner_message(self):
        llm = _make_llm()
        node, _ = make_preprocessor_node(llm)
        result = node(_make_state("Give me a recipe for pasta"))
        assert "Finnie" in result["response"]
        assert "not qualified" in result["response"].lower()

    def test_route_returns_blocked_for_out_of_scope(self):
        llm = _make_llm()
        node, route = make_preprocessor_node(llm)
        state = _make_state("How do I write a Java program?")
        state.update(node(state))
        assert route(state) == "blocked"

    def test_llm_not_called_for_out_of_scope(self):
        llm = _make_llm()
        node, _ = make_preprocessor_node(llm)
        node(_make_state("Best tips for landscaping my backyard"))
        llm.invoke.assert_not_called()

    def test_finance_query_not_blocked(self):
        llm = _make_llm("What is an ETF?")
        node, route = make_preprocessor_node(llm)
        state = _make_state("What is an ETF?")
        state.update(node(state))
        assert route(state) == "ok"

    def test_query_correction_note_none_when_blocked(self):
        llm = _make_llm()
        node, _ = make_preprocessor_node(llm)
        result = node(_make_state("How do I get into acting?"))
        assert result["query_correction_note"] is None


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
